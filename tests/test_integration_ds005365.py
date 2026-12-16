"""End-to-end test.

This test transcribes ``repos/fmriprep-resampling-demo/resample.ipynb`` using
only nipost (plus templateflow, nibabel, nilearn).  It asserts byte-exact
checksums, which are nipost's own.

Two deliberate departures from the notebook's own checksum:

- The notebook used an old version of nilearn that defaulted to
  ``copy_header=False``. Rather than preserve that behavior, we update to
  ``copy_header=True``, and update the checksum.
- ``reconstruct_fieldmap`` evaluates the splines at each target voxel, rather
  than reconstructing over the fieldmap reference and resampling. See the
  test's docstring.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('bids')
pytest.importorskip('templateflow')

data = Path(__file__).parent / 'data'


def have_data() -> bool:
    """Checks whether data are present.

    If the submodule is not checked out or the data are not fetched, this will return False.
    """
    sub = 'sub-CISC13877'
    func_ents = 'task-rest_dir-AP_run-01'
    return all(
        (data / file).exists()
        for file in (
            f'ds005365/{sub}/func/{sub}_{func_ents}_bold.nii.gz',
            f'ds005365-fmriprep/{sub}/anat/{sub}_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
            f'ds005365-fmriprep/{sub}/fmap/{sub}_run-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz',
            f'ds005365-fmriprep/{sub}/fmap/{sub}_run-01_fmapid-auto00000_desc-epi_fieldmap.nii.gz',
            f'ds005365-fmriprep/{sub}/fmap/{sub}_run-01_fmapid-auto00000_desc-preproc_fieldmap.nii.gz',
            f'ds005365-fmriprep/{sub}/func/{sub}_{func_ents}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
            f'ds005365-fmriprep/{sub}/func/{sub}_{func_ents}_from-boldref_to-auto00000_mode-image_xfm.txt',
            f'ds005365-fmriprep/{sub}/func/{sub}_{func_ents}_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt',
        )
    )


pytestmark = pytest.mark.skipif(
    not have_data(),
    reason='NIPOST_DEMO_ROOT not set or demo DataLad inputs not fetched',
)


def test_demo_reproduces_checksum() -> None:
    """Lock the end-to-end resampling output, using only nipost.

    These checksums started as the fmriprep-resampling-demo's, and matched it until
    reconstruct_fieldmap() stopped reconstructing over the fieldmap reference's
    field-of-view (first by reconstructing over the target's bounding box, now by
    evaluating the splines at each target voxel).
    The demo, like fMRIPrep and SDCFlows, reconstructs over the fieldmap reference
    and resamples afterwards, which leaves any target voxel outside the fieldmap's
    field-of-view at 0 Hz. Parity with the demo would mean reproducing that, so the
    checksums below are nipost's own.
    They also include the per-frame Jacobian modulation, which the demo does not apply.
    """
    from bids import BIDSLayout
    from nibabel import Nifti1Image
    from nibabel.spatialimages import SpatialImage
    from nilearn import image as nli
    from templateflow import TemplateFlowClient

    from nipost import (
        get_pe_info,
        load_transforms,
        reconstruct_fieldmap,
        reconstruct_gradient,
        resample_image,
    )
    from nipost.bids import collect_derivatives, collect_fieldmaps
    from nipost.bids.spec import load_spec

    # nb.load variant that validates API compatibility
    from nipost.epi import load_api

    tf = TemplateFlowClient()

    raw = BIDSLayout(data / 'ds005365')
    deriv_root = data / 'ds005365-fmriprep'

    template = 'MNI152NLin2009cAsym'
    bold_file = raw.get(suffix='bold', extension='.nii.gz')[0]
    MNI_file = tf.get(template=template, suffix='mask', desc='brain', resolution='02')

    # Spec-declared entities override these, so the raw source entities
    # (suffix='bold', extension='.nii.gz') can be passed through as-is.
    bold_entities = bold_file.get_entities()
    subject = bold_entities['subject']

    # No cohort in this template, so params can take it as-is. A cohort space
    # would need sanitize_space() first -- collect_derivatives uses param
    # values verbatim.
    anat = collect_derivatives(
        deriv_root,
        spec=load_spec('anat'),
        entities={'subject': subject},
        params={'space': [template]},
    )
    fmaps = collect_fieldmaps(deriv_root, entities={'subject': subject})
    func = collect_derivatives(
        deriv_root,
        spec=load_spec('func'),
        entities=bold_entities,
        params={'fmapid': list(fmaps['fieldmaps'])},
    )

    transforms = func['transforms']
    anat2std_xfm = anat['transforms'][template]['forward']

    # Select the boldref->anat leg. ds005365 was preprocessed per-run, so
    # run2anat is present; a session- or subject-level dataset instead
    # supplies a run2<level> / <level>2anat pair.
    run2anat_xfms = next(
        [transforms[k] for k in keyset]
        for keyset in [
            ['run2anat'],
            ['run2session', 'session2anat'],
            ['run2subject', 'subject2anat'],
        ]
        if all(k in transforms for k in keyset)
    )

    bold2std_xfms = [transforms['hmc'], *run2anat_xfms, anat2std_xfm]

    # The run's fieldmap is the one ID with a transform for it
    fmapid, fmap_xfms = next((k, v) for k, v in func['fmap_transforms'].items() if v)
    run2fmap_xfm = fmap_xfms['run2fmap']
    fmap2std_xfms = [run2fmap_xfm, *run2anat_xfms, anat2std_xfm]
    fmap2std_inv = [True, *[False] * (len(run2anat_xfms) + 1)]

    coeff_files = fmaps['fieldmaps'][fmapid]['coeffs']

    MNI_full = load_api(MNI_file, Nifti1Image)
    # If the target doesn't match, we can't validate the final result.
    # The result depends on the target's grid and on the voxels crop_img keeps, not on
    # how the mask is stored: TemplateFlow 2.0 stores it as 0/1 rather than as 0/255
    # with a 1/255 scale factor, which changes the file but not the result.
    mask = np.asanyarray(MNI_full.dataobj) > 0
    assert sha256(MNI_full.affine.tobytes() + mask.tobytes()).hexdigest()[:8] == '82f22b99'

    bold = load_api(bold_file, SpatialImage)
    pe_info = get_pe_info(bold_file.get_metadata(), bold)
    MNI = nli.crop_img(MNI_full, copy_header=True)
    coeffs = [load_api(path, SpatialImage) for path in coeff_files]

    bold2std = load_transforms(
        bold2std_xfms, inverse=[False]
    )  # single-element inverse list broadcasts to all transforms in the chain
    fmap2std = load_transforms(fmap2std_xfms, inverse=fmap2std_inv)
    fmap2epi = load_transforms([run2fmap_xfm], inverse=[True])

    fmap_std = reconstruct_fieldmap(coeffs, MNI, fmap2std)
    grad_std = reconstruct_gradient(coeffs, MNI, fmap2std, fmap2epi)

    bold_mni = resample_image(
        source=bold,
        target=MNI,
        transforms=bold2std,
        fieldmap=fmap_std,
        pe_info=pe_info,
        fieldmap_gradient=grad_std,
        mode='grid-constant',
    )

    # Data and affine are the important bits
    assert sha256(np.asanyarray(bold_mni.dataobj).tobytes()).hexdigest()[:8] == 'e6dd33fa'
    assert sha256(bold_mni.affine.tobytes()).hexdigest()[:8] == 'c532bd33'
    # The full serialization (with header) is worth checking too
    assert sha256(bold_mni.to_bytes()).hexdigest()[:8] == '1d8a5c1e'
