from pathlib import Path
from typing import Any

import nibabel as nb
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from nipost import correct_slice_timing

AFFINE = nb.affines.from_matvec(np.diag([-2.0, 2.0, 2.5]), [4, -5, -3])
TIMING: dict[str, Any] = {'repetition_time': 0.8, 'reference_time': 0.35}
SLICE_TIMES = [0.0, 0.4, 0.1, 0.5, 0.2, 0.7]


@pytest.fixture(scope='module')
def afni():
    """Synthetic series and their correction by 3dTshift (see the README beside the file)."""
    with np.load(Path(__file__).parent / 'data/tshift/tshift_reference.npz') as npz:
        reference = dict(npz)

    assert reference['slice_times'].tolist() == SLICE_TIMES
    return reference


def image(data, **header):
    img = nb.Nifti1Image(data, AFFINE)
    img.header.set_xyzt_units('mm', 'sec')
    img.header.set_zooms((2, 2, 2.5, 0.8))
    for field, value in header.items():
        img.header[field] = value

    return img


def assert_matches_tshift(actual, expected):
    """Rounded values may differ by 1 at ties, which float32 arithmetic decides."""
    difference = np.abs(actual.astype('f8') - expected)
    assert difference.max() <= 1
    assert (difference > 0).mean() < 1e-3


@pytest.mark.parametrize(
    ('reference', 'kwargs'),
    [
        ('tshift_int16', {}),
        ('tshift_int16', {'nthreads': 4}),
        ('tshift_dummy_scans', {'dummy_scans': 3}),
        ('tshift_reversed', {'slice_encoding_direction': 'k-'}),
        ('tshift_start', {'reference_time': 0}),
    ],
)
def test_matches_tshift(afni, reference, kwargs):
    bold = image(afni['int16'])

    corrected = correct_slice_timing(bold, SLICE_TIMES, **(TIMING | kwargs))

    assert corrected.get_data_dtype() == np.int16
    data = np.asanyarray(corrected.dataobj)
    assert data.dtype == np.int16
    assert_matches_tshift(data, afni[reference])
    assert not np.array_equal(data, afni['int16'])


def test_matches_tshift_uint8(afni):
    corrected = correct_slice_timing(image(afni['uint8']), SLICE_TIMES, **TIMING)

    assert corrected.get_data_dtype() == np.uint8
    assert_matches_tshift(np.asanyarray(corrected.dataobj), afni['tshift_uint8'])


def test_matches_tshift_float32(afni):
    corrected = correct_slice_timing(image(afni['int16'].astype('f4')), SLICE_TIMES, **TIMING)

    assert corrected.get_data_dtype() == np.float32
    assert_allclose(corrected.get_fdata(), afni['tshift_float32'], rtol=1e-6, atol=1e-3)


def test_matches_tshift_scaled(afni, tmp_path):
    """Scaled integers are rounded to multiples of the slope, and returned as float32."""
    scaled = image(afni['int16'])
    scaled.header.set_slope_inter(0.25, 0)  # nibabel then takes the data as stored values
    scaled.to_filename(tmp_path / 'scaled.nii')
    bold = nb.Nifti1Image.from_filename(tmp_path / 'scaled.nii')
    assert bold.get_fdata().max() == afni['int16'].max() * 0.25

    corrected = correct_slice_timing(bold, SLICE_TIMES, **TIMING)

    assert corrected.get_data_dtype() == np.float32
    assert_matches_tshift(corrected.get_fdata() / 0.25, afni['tshift_scaled'])
    corrected.to_filename(tmp_path / 'corrected.nii')
    assert_array_equal(
        nb.Nifti1Image.from_filename(tmp_path / 'corrected.nii').get_fdata(), corrected.get_fdata()
    )


@pytest.mark.parametrize('dtype', ['i2', 'u2', 'i4', 'f8'])
def test_without_rounding(afni, dtype):
    """Values are not rounded on request, nor for types that 3dTshift does not keep."""
    bold = image(afni['int16'].astype(dtype), datatype=0)
    bold.set_data_dtype(dtype)

    corrected = correct_slice_timing(bold, SLICE_TIMES, round_integers=dtype != 'i2', **TIMING)

    assert corrected.get_data_dtype() == np.float32
    assert_allclose(corrected.get_fdata(), afni['tshift_float32'], rtol=1e-6, atol=1e-3)


def test_intercept_is_not_rounded(afni, tmp_path):
    scaled = image(afni['int16'])
    scaled.header.set_slope_inter(0.25, 10)
    scaled.to_filename(tmp_path / 'scaled.nii')

    bold = nb.Nifti1Image.from_filename(tmp_path / 'scaled.nii')

    corrected = correct_slice_timing(bold, SLICE_TIMES, **TIMING)

    assert_allclose(corrected.get_fdata(), afni['tshift_float32'] * 0.25 + 10, atol=1e-3)


@pytest.mark.parametrize('direction', ['i', 'i-', 'j', 'j-'])
def test_slice_axis(afni, direction):
    """Slices along other axes are corrected as those along the third."""
    axis = 'ij'.index(direction[0])
    expected = correct_slice_timing(
        image(afni['int16']),
        SLICE_TIMES,
        slice_encoding_direction='k-' if direction.endswith('-') else 'k',
        **TIMING,
    )

    corrected = correct_slice_timing(
        image(np.moveaxis(afni['int16'], 2, axis)),
        SLICE_TIMES,
        slice_encoding_direction=direction,
        **TIMING,
    )

    assert_array_equal(np.moveaxis(corrected.get_fdata(), axis, 2), expected.get_fdata())


def test_recovers_signal():
    """An oscillation sampled at the slice times is recovered at the reference time."""

    def signal(times):
        return 500 + 20 * np.sin(2 * np.pi * 0.08 * times)

    volumes = 0.8 * np.arange(200)
    data = signal(volumes + np.array(SLICE_TIMES)[:, np.newaxis])
    bold = image(np.broadcast_to(data, (2, 2, 6, 200)).astype('f4'))

    corrected = correct_slice_timing(bold, SLICE_TIMES, **TIMING).get_fdata()

    middle = slice(40, -40)  # Away from the ends, where the series is extrapolated
    expected = np.broadcast_to(signal(volumes + 0.35), corrected.shape)
    assert np.abs(bold.get_fdata() - expected)[..., middle].max() > 2
    assert_allclose(corrected[..., middle], expected[..., middle], atol=0.2)


def test_unshifted_volumes_and_slices(afni):
    """Dummy scans, and slices within 0.001 TR of the reference time, are not changed."""
    data = afni['int16'].astype('f4')
    times = [0.35, 0.35 + 0.0009 * 0.8, 0.35 + 0.0011 * 0.8, 0.5, 0.2, 0.7]

    corrected = correct_slice_timing(image(data), times, dummy_scans=3, **TIMING).get_fdata()

    assert_array_equal(corrected[..., :3], data[..., :3])
    changed = [not np.array_equal(corrected[:, :, k], data[:, :, k]) for k in range(6)]
    assert changed == [False, False, True, True, True, True]


@pytest.mark.parametrize('dtype', ['i2', 'f4'])
def test_source_is_not_modified(afni, dtype):
    data = afni['int16'].astype(dtype)
    bold = image(data.copy(), toffset=0.1)

    correct_slice_timing(bold, SLICE_TIMES, **TIMING)

    assert_array_equal(np.asanyarray(bold.dataobj), data)
    assert_allclose(bold.header['toffset'], 0.1)


@pytest.mark.parametrize(('units', 'toffset'), [('sec', 0.35), ('msec', 350), ('unknown', 0.35)])
def test_header(afni, units, toffset):
    bold = image(afni['int16'], slice_code=1, slice_duration=0.1, slice_end=5)
    bold.header.set_xyzt_units('mm', units)
    bold.set_sform(AFFINE, code=1)
    bold.set_qform(np.diag([2, 2, 2.5, 1]), code=2)

    corrected = correct_slice_timing(bold, SLICE_TIMES, **TIMING)

    assert_allclose(corrected.header['toffset'], toffset)
    for field in ('slice_code', 'slice_duration', 'slice_start', 'slice_end'):
        assert corrected.header[field] == 0

    assert corrected.header.get_zooms() == bold.header.get_zooms()
    assert corrected.header.get_xyzt_units() == ('mm', units)
    for form in ('get_sform', 'get_qform'):
        expected, expected_code = getattr(bold, form)(coded=True)
        actual, code = getattr(corrected, form)(coded=True)
        assert_allclose(actual, expected)
        assert code == expected_code


def test_other_image_class(afni):
    """Formats without the NIfTI timing fields work too."""
    bold = nb.Spm99AnalyzeImage(afni['int16'], AFFINE)

    corrected = correct_slice_timing(bold, SLICE_TIMES, **TIMING)

    assert isinstance(corrected, nb.Spm99AnalyzeImage)
    assert_matches_tshift(np.asanyarray(corrected.dataobj), afni['tshift_int16'])


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'slice_times': SLICE_TIMES[:-1]}, 'Expected 6 slice_times'),
        ({'slice_times': [*SLICE_TIMES[:-1], 0.85]}, 'slice_times must be between'),
        ({'slice_times': [*SLICE_TIMES[:-1], -0.1]}, 'slice_times must be between'),
        ({'slice_times': [*SLICE_TIMES[:-1], np.nan]}, 'slice_times must be between'),
        ({'slice_encoding_direction': 'j'}, 'Expected 3 slice_times'),
        ({'slice_encoding_direction': 'z'}, 'Unknown slice_encoding_direction'),
        ({'repetition_time': 0}, 'repetition_time must be positive'),
        ({'repetition_time': np.nan}, 'repetition_time must be positive'),
        ({'reference_time': 0.9}, 'reference_time must be between'),
        ({'dummy_scans': 36}, 'At least 5 volumes'),
        ({'dummy_scans': -1}, 'At least 5 volumes'),
    ],
)
def test_invalid_input(afni, kwargs, match):
    with pytest.raises(ValueError, match=match):
        correct_slice_timing(
            image(afni['int16']),
            **({'slice_times': SLICE_TIMES} | TIMING | kwargs),
        )


def test_shortest_series(afni):
    correct_slice_timing(image(afni['int16']), SLICE_TIMES, dummy_scans=35, **TIMING)


def test_requires_4d(afni):
    with pytest.raises(ValueError, match='must be 4D'):
        correct_slice_timing(nb.Nifti1Image(afni['int16'][..., 0], AFFINE), SLICE_TIMES, **TIMING)
