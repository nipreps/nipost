"""Run the README's multi-echo examples on a simulated run whose combined series is known."""

import json
import re
from pathlib import Path

import h5py
import nibabel as nb
import nitransforms as nt
import numpy as np
import pytest
from nibabel.affines import apply_affine, from_matvec

pytest.importorskip('bids')
pytest.importorskip('niworkflows')

README = Path(__file__).parent.parent / 'README.md'

SPACE = 'MNI152NLin2009cAsym'
PREFIX = 'sub-01_task-rest'
TRT = 0.05
FIELD = 30.0  # Hz, a shift of 1.5 voxels
ECHO_SIGNAL = (1000.0, 600.0, 300.0)

BOLD_AFFINE = from_matvec(np.diag([3.0, 3.0, 3.0]), [-45, -45, -45])
BOLD_SHAPE = (31, 31, 31)
TARGET_AFFINE = from_matvec(np.diag([2.5, 2.5, 2.5]), [-40, -40, -40])
TARGET_SHAPE = (33, 33, 33)

# Each maps points of the space it resamples to, to points of the space it resamples from
BOLDREF_TO_ORIG = [
    from_matvec(nb.eulerangles.euler2mat(z=0.02 * t, x=-0.01 * t), [0.5 * t, -0.8 * t, 0.3 * t])
    for t in range(4)
]
ANAT_TO_BOLDREF = from_matvec(nb.eulerangles.euler2mat(z=0.1, y=0.05), [2, -3, 1])
STD_TO_ANAT_SHIFT = np.array([1.5, -2.0, 2.5])


def grid_points(shape, affine):
    return apply_affine(affine, np.moveaxis(np.indices(shape), 0, -1))


def head(points, volume):
    """A smooth, off-center head in the BOLD reference space, of varying intensity."""
    center, width = np.array([4.0, -3.0, 2.0]), np.array([13.0, 16.0, 12.0])
    return (1 + 0.1 * volume) * np.exp(-0.5 * (((points - center) / width) ** 2).sum(-1))


def echo_weights(points):
    """Weights that vary linearly, so linear interpolation is exact, and sum to 1."""
    ramp = points[..., 0] / 200
    return np.stack([0.4 + ramp, np.full(ramp.shape, 0.35), 0.25 - ramp], axis=-1)


def write_warp(path, shift):
    """Write an ITK composite displacement field that moves every point by ``shift``."""
    shape = (15, 15, 15)
    lps_shift = shift * [-1, -1, 1]
    fixed = [*shape, *(-70.0,) * 3, *(10.0,) * 3, *np.eye(3).ravel()]
    with h5py.File(path, 'w') as f:
        group = f.create_group('TransformGroup')
        group.create_group('0')['TransformType'] = [b'CompositeTransform_double_3_3']
        field = group.create_group('1')
        field['TransformType'] = [b'DisplacementFieldTransform_double_3_3']
        field['TransformFixedParameters'] = np.array(fixed)
        field['TransformParameters'] = np.tile(lps_shift, np.prod(shape))


@pytest.fixture(params=[True, False], ids=['SDC', 'no SDC'])
def namespace(request, tmp_path):
    """The variables the README expects its reader to define, for a simulated run."""
    root = tmp_path / 'derivatives'
    func, anat, fmap = (root / 'sub-01' / name for name in ('func', 'anat', 'fmap'))
    for path in (func, anat, fmap):
        path.mkdir(parents=True)

    description = {'Name': 'x', 'BIDSVersion': '1.8.0', 'DatasetType': 'derivative'}
    (root / 'dataset_description.json').write_text(json.dumps(description))

    # Each volume is the head, moved and then shifted along j by the field
    field = FIELD if request.param else 0.0
    ijk = np.moveaxis(np.indices(BOLD_SHAPE), 0, -1) - [0, field * TRT, 0]
    series = np.stack(
        [
            head(apply_affine(np.linalg.inv(xfm) @ BOLD_AFFINE, ijk), volume)
            for volume, xfm in enumerate(BOLDREF_TO_ORIG)
        ],
        axis=-1,
    )
    echo_files = []
    for index, signal in enumerate(ECHO_SIGNAL, start=1):
        echo_files.append(tmp_path / f'{PREFIX}_echo-{index}_bold.nii.gz')
        nb.Nifti1Image((signal * series).astype('f4'), BOLD_AFFINE).to_filename(echo_files[-1])

    boldref_points = grid_points(BOLD_SHAPE, BOLD_AFFINE)
    weights_file = tmp_path / 'weights.nii.gz'
    nb.Nifti1Image(echo_weights(boldref_points).astype('f4'), BOLD_AFFINE).to_filename(
        weights_file
    )
    nb.Nifti1Image(head(boldref_points, 0).astype('f4'), BOLD_AFFINE).to_filename(
        func / f'{PREFIX}_desc-coreg_boldref.nii.gz'
    )

    nt.linear.LinearTransformsMapping(BOLDREF_TO_ORIG).to_filename(
        func / f'{PREFIX}_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt', fmt='itk'
    )
    nt.Affine(ANAT_TO_BOLDREF).to_filename(
        func / f'{PREFIX}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt', fmt='itk'
    )
    write_warp(anat / f'sub-01_from-T1w_to-{SPACE}_mode-image_xfm.h5', STD_TO_ANAT_SHIFT)

    if request.param:
        nt.Affine(from_matvec(np.eye(3), [1, 2, 3])).to_filename(
            func / f'{PREFIX}_from-boldref_to-auto00000_mode-image_xfm.txt', fmt='itk'
        )
        # Equal coefficients make a uniform field
        coefficients = nb.Nifti1Image(
            np.full((13, 13, 13), FIELD, 'f4'),
            from_matvec(np.eye(3) * 20, [-120] * 3),
        )
        coefficients.to_filename(fmap / 'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz')

    return {
        'deriv_root': root,
        'subject': '01',
        'bold_entities': {'subject': '01', 'task': 'rest'},
        'bold_metadata': {'PhaseEncodingDirection': 'j', 'TotalReadoutTime': TRT},
        'bold_file': echo_files[0],
        'echo_files': echo_files,
        'weights_file': weights_file,
        'target': nb.Nifti1Image(np.zeros(TARGET_SHAPE, 'u1'), TARGET_AFFINE),
    }


def run_example(heading, namespace):
    """Run the first Python block below a heading of the README."""
    text = README.read_text(encoding='utf-8')
    section = text[text.index(f'# {heading}\n') :]
    match = re.search(r'```python\n(.*?)```', section, flags=re.DOTALL)
    assert match is not None
    exec(compile(match[1], f'README.md: {heading}', 'exec'), namespace)  # noqa: S102


@pytest.mark.parametrize(
    'heading',
    [
        'Combine in the BOLD reference space (recommended)',
        'Combine in the target space (experimental)',
    ],
)
def test_multi_echo_examples(heading, namespace):
    run_example('Quick start', namespace)
    run_example(heading, namespace)

    combined = namespace['combined_std']
    assert combined.shape == (*TARGET_SHAPE, len(BOLDREF_TO_ORIG))
    np.testing.assert_allclose(combined.affine, TARGET_AFFINE)

    points = apply_affine(
        ANAT_TO_BOLDREF, grid_points(TARGET_SHAPE, TARGET_AFFINE) + STD_TO_ANAT_SHIFT
    )
    scale = echo_weights(points) @ ECHO_SIGNAL
    expected = np.stack(
        [scale * head(points, volume) for volume in range(len(BOLDREF_TO_ORIG))],
        axis=-1,
    )
    # Away from the edge of the BOLD grid, whose voxels may move out of it
    inside = (np.abs(points) < 32).all(-1)
    assert inside.mean() > 0.4
    error = np.abs(combined.get_fdata() - expected)[inside]
    # Interpolation alone gives 0.05%; a missing or wrong step gives about 2% or more
    assert error.max() < 0.005 * expected.max()
