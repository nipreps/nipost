import nibabel as nb
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from nipost import combine_echoes

SHAPE = (4, 5, 3)
AFFINE = nb.affines.from_matvec(np.diag([-2.0, 2.0, 2.5]), [4, -5, -3])


def image(data, affine=AFFINE):
    return nb.Nifti1Image(np.asarray(data, dtype='f4'), affine)


def make_echoes(n_echoes=3, shape=(*SHAPE, 6)):
    rng = np.random.default_rng(1)
    return [image(rng.uniform(100, 1000, shape)) for _ in range(n_echoes)]


def make_weights(n_echoes=3):
    """Weights that sum to 1, except in one voxel without any and one at half weight."""
    weights = np.random.default_rng(0).uniform(0.1, 1, (*SHAPE, n_echoes))
    weights /= weights.sum(axis=-1, keepdims=True)
    weights[0, 0, 0] = 0
    weights[1, 1, 1] *= 0.5  # e.g., at the edge of the brain after interpolation
    return image(weights)


@pytest.mark.parametrize('shape', [SHAPE, (*SHAPE, 1), (*SHAPE, 6)])
def test_combine_echoes(shape):
    echoes, weights = make_echoes(shape=shape), make_weights()

    combined = combine_echoes(echoes, weights)

    assert combined.shape == shape
    data = combined.get_fdata()
    signal = np.stack([echo.get_fdata() for echo in echoes])
    for ijk in np.ndindex(SHAPE):
        if ijk == (0, 0, 0):
            assert_array_equal(data[ijk], 0)
            continue

        expected = np.average(signal[:, *ijk], axis=0, weights=weights.get_fdata()[ijk])
        assert_allclose(data[ijk], expected, rtol=1e-5)


@pytest.mark.parametrize('weight_volumes', [[2, 1, 0], np.array([2, 1, 0])])
def test_combine_echoes_weight_volumes(weight_volumes):
    echoes, weights = make_echoes(), make_weights()

    reordered = combine_echoes(echoes[::-1], weights, weight_volumes=weight_volumes)

    assert_allclose(reordered.get_fdata(), combine_echoes(echoes, weights).get_fdata(), rtol=1e-5)


@pytest.mark.parametrize('shape', [SHAPE, (*SHAPE, 6)])
@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_combine_echoes_ignores_unweighted_signal(shape, value):
    """An echo without weight in a voxel does not matter there, even if it is not finite."""
    weights = np.full((*SHAPE, 2), 0.5)
    weights[0, 0, 0] = [0, 1]
    weights[1, 1, 1] = 0
    bad = np.full(shape, 4.0)
    bad[0, 0, 0] = bad[1, 1, 1] = value

    combined = combine_echoes([image(bad), image(np.full(shape, 2.0))], image(weights))

    expected = np.full(shape, 3.0)
    expected[0, 0, 0] = 2
    expected[1, 1, 1] = 0
    assert_array_equal(combined.get_fdata(), expected)


@pytest.mark.parametrize('value', [-0.1, np.nan, np.inf])
def test_combine_echoes_rejects_bad_weights(value):
    weights = np.full((*SHAPE, 3), 0.5)
    weights[1, 1, 1, 1] = value

    with pytest.raises(ValueError, match='finite and not negative'):
        combine_echoes(make_echoes(), image(weights))


def test_combine_echoes_header(tmp_path):
    """The header is that of the first echo, but for the dtype and scaling of its data."""
    echoes = []
    for index, echo in enumerate(make_echoes()):
        echo.header.set_zooms((2.0, 2.0, 2.5, 1.5))
        echo.header.set_xyzt_units('mm', 'sec')
        echo.set_sform(AFFINE, code='scanner')
        echo.set_data_dtype('int16')  # Stored with a slope and intercept
        echo.to_filename(tmp_path / f'echo-{index}.nii')
        echoes.append(nb.Nifti1Image.from_filename(tmp_path / f'echo-{index}.nii'))

    combined = combine_echoes(echoes, make_weights())
    combined.to_filename(tmp_path / 'combined.nii')
    loaded = nb.Nifti1Image.from_filename(tmp_path / 'combined.nii')

    assert loaded.get_data_dtype() == np.float32
    assert loaded.header.get_zooms() == (2.0, 2.0, 2.5, 1.5)
    assert loaded.header.get_xyzt_units() == ('mm', 'sec')
    assert loaded.get_sform(coded=True)[1] == 1
    assert_allclose(loaded.affine, AFFINE)
    assert_array_equal(loaded.get_fdata(), combined.get_fdata())
    # The inputs are neither changed nor cached
    assert echoes[0].get_data_dtype() == np.int16
    assert not any(echo.in_memory for echo in echoes)


SHIFTED = nb.affines.from_matvec(AFFINE[:3, :3], AFFINE[:3, 3] + 0.5)


@pytest.mark.parametrize(
    ('echoes', 'weights', 'weight_volumes', 'match'),
    [
        ([], make_weights(), None, 'At least one echo'),
        (make_echoes(shape=SHAPE[:2]), make_weights(), None, '3D or 4D'),
        (
            [*make_echoes(2), *make_echoes(1, (*SHAPE, 5))],
            make_weights(),
            None,
            'shape and affine of the first',
        ),
        (
            [*make_echoes(2), image(np.zeros((*SHAPE, 6)), SHIFTED)],
            make_weights(),
            None,
            'shape and affine of the first',
        ),
        (make_echoes(), image(np.ones(SHAPE)), None, 'weights must be 4D'),
        (make_echoes(), image(np.ones((2, 2, 2, 3))), None, 'on the voxel grid'),
        (make_echoes(), image(np.ones((*SHAPE, 3)), SHIFTED), None, 'on the voxel grid'),
        (make_echoes(), make_weights(2), None, 'Expected 3 volumes of weights'),
        (make_echoes(), make_weights(), [0, 1], 'Expected 3 weight_volumes'),
        (make_echoes(), make_weights(), [0, 1, 3], 'integers from 0 to 2'),
        (make_echoes(), make_weights(), [0, 1, -1], 'integers from 0 to 2'),
        (make_echoes(), make_weights(), [0, 1, 1], 'integers from 0 to 2'),
        (make_echoes(), make_weights(), [0.0, 1.0, 2.0], 'integers from 0 to 2'),
        (make_echoes(2), make_weights(2), [False, True], 'integers from 0 to 1'),
    ],
)
def test_combine_echoes_errors(echoes, weights, weight_volumes, match):
    with pytest.raises(ValueError, match=match):
        combine_echoes(echoes, weights, weight_volumes=weight_volumes)
