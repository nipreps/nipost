# tests/test_epi.py
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from nibabel.spatialimages import SpatialImage

import nipost.epi
from nipost.epi import ensure_positive_cosines, get_pe_info, get_trt

PRS_AFFINE = np.array([[0.0, 2, 0, 0], [-2, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]])


def _img(affine):
    return nb.Nifti1Image(np.zeros((4, 4, 4, 4), dtype='f4'), affine)


def test_ensure_positive_cosines_flips_negative_axes():
    # LAS-ish affine: negative i cosine
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    img = _img(affine)
    with pytest.warns(DeprecationWarning, match='get_pe_info'):
        reoriented, axcodes = ensure_positive_cosines(img)
    ornt = nb.io_orientation(reoriented.affine)
    assert np.all(ornt[:, 1] == 1)  # all positive cosines
    assert axcodes == nb.orientations.aff2axcodes(affine)


def test_get_trt_direct_total_readout_time():
    assert get_trt({'TotalReadoutTime': 0.05}) == 0.05


@pytest.mark.parametrize('to_path', [str, Path])
def test_get_trt_effective_echo_spacing(tmp_path, to_path):
    img = _img(np.eye(4))  # shape (4,4,4); PE axis j -> npe = 4
    p = tmp_path / 'bold.nii.gz'
    img.to_filename(p)
    meta = {'EffectiveEchoSpacing': 0.001, 'PhaseEncodingDirection': 'j'}
    # trt = ees * (npe - 1) = 0.001 * 3
    assert get_trt(meta, to_path(p)) == pytest.approx(0.003)


def test_get_trt_fallback():
    assert get_trt({}, fallback=0.1) == 0.1


@pytest.mark.parametrize('fallback', [0.0, -0.1])
def test_get_trt_rejects_nonpositive_fallback(fallback):
    assert get_trt({'TotalReadoutTime': 0.05}, fallback=fallback) == 0.05
    with pytest.raises(ValueError, match='fallback must be positive'):
        get_trt({}, fallback=fallback)


def test_get_trt_unknown_raises():
    with pytest.raises(ValueError):
        get_trt({})


@pytest.mark.parametrize(
    'affine', [np.eye(4), np.diag([-2.0, 2, 2, 1]), PRS_AFFINE], ids=['RAS', 'LAS', 'PRS']
)
def test_get_pe_info(affine):
    """Validate that pe_info is determined strictly from metadata, not orientation.

    This looks like weird overkill, but the previous prepare_epi() function flipped images
    and had to adjust the axis and sign accordingly. Making sure we do the simple, correct thing.
    """
    img = _img(affine)
    nvols = img.shape[3]
    md: dict[str, str | float] = {'TotalReadoutTime': (trt := 0.05)}
    for axis, ijk in enumerate('ijk'):
        for pedir, signed_trt in ((f'{ijk}', trt), (f'{ijk}-', -trt)):
            md['PhaseEncodingDirection'] = pedir
            assert get_pe_info(md, img) == [(axis, signed_trt)] * nvols


def test_get_pe_info_3d():
    meta = {'PhaseEncodingDirection': 'j', 'TotalReadoutTime': 0.05}
    assert get_pe_info(meta, nb.Nifti1Image(np.zeros((4, 4, 4), 'f4'), np.eye(4))) == [(1, 0.05)]


def test_get_pe_info_leaves_data_unread(tmp_path):
    # TRT from echo spacing needs N_pe, from the header: 0.001 * (4 - 1)
    _img(np.eye(4)).to_filename(tmp_path / 'bold.nii.gz')
    img = nipost.epi.load_api(tmp_path / 'bold.nii.gz', SpatialImage)
    meta = {'PhaseEncodingDirection': 'j-', 'EffectiveEchoSpacing': 0.001}
    assert get_pe_info(meta, img) == [(1, pytest.approx(-0.003))] * 4
    assert not img.in_memory


def test_get_pe_info_requires_direction():
    with pytest.raises(ValueError, match='PhaseEncodingDirection'):
        get_pe_info({'TotalReadoutTime': 0.05}, _img(np.eye(4)))
