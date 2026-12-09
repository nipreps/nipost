"""Resampling with a dynamic fieldmap: one field per volume, on the source grid."""

import nibabel as nb
import nitransforms as nt
import numpy as np
import pytest
from numpy.testing import assert_allclose

from nipost import get_pe_info, reconstruct_fieldmap, resample_image
from nipost.resampling import resample_series
from tests.test_fieldmap_reconstruct import ramp_coefficients
from tests.test_frame_jacobian import RAS_2MM, epi, frame_jacobians

SHAPE = (12, 14, 10)
PE_AXIS = 1
TRT = 0.05


def smooth_field(rng, shape=SHAPE, amplitude=20.0):
    """A smooth random field (Hz), so linear interpolation is accurate."""
    grids = np.meshgrid(*(np.linspace(0, np.pi, n) for n in shape), indexing='ij')
    phases = rng.uniform(0, np.pi, size=3)
    return (
        amplitude
        * np.sin(grids[0] + phases[0])
        * np.cos(grids[1] + phases[1])
        * np.sin(grids[2] + phases[2])
    ).astype('f4')


def img(data, affine=None):
    return nb.Nifti1Image(np.asarray(data, dtype='f4'), np.eye(4) if affine is None else affine)


def resample(source, fieldmap, transforms=None, jacobian=False, space='source'):
    """Resample onto the grid of ``source``, along PE_AXIS with readout time TRT."""
    nvols = source.shape[3] if source.ndim == 4 else 1
    out = resample_image(
        source=source,
        target=img(np.zeros(SHAPE), source.affine),
        transforms=transforms if transforms is not None else nt.Affine(),
        fieldmap=fieldmap,
        pe_info=[(PE_AXIS, TRT)] * nvols,
        fieldmap_gradient='estimate' if jacobian else None,
        order=1,
        mode='nearest',
        fieldmap_space=space,
    )
    return np.asanyarray(out.dataobj)


def test_identical_volumes_match_target_space():
    """Without head motion, a field repeated for every volume matches the static path."""
    rng = np.random.default_rng(0)
    data = rng.random((*SHAPE, 3))
    field = smooth_field(rng)

    static = resample(img(data), img(field), space='target')
    dynamic = resample(img(data), img(np.stack([field] * 3, axis=-1)))

    assert_allclose(dynamic, static, atol=1e-5)


def test_each_volume_uses_its_field():
    """Each volume is corrected with its own field."""
    rng = np.random.default_rng(1)
    data = rng.random((*SHAPE, 2))
    fields = [smooth_field(rng), smooth_field(rng)]

    dynamic = resample(img(data), img(np.stack(fields, axis=-1)))

    for vol, field in enumerate(fields):
        static = resample(img(data[..., vol]), img(field), space='target')
        assert_allclose(dynamic[..., vol], static, atol=1e-5)


def test_field_moves_with_head():
    """Each volume's field is sampled after head motion.

    Volume 1 is volume 0 translated by one voxel along the first (non-PE) axis, and
    its field is translated likewise. Correcting it with that field matches
    correcting it with the reference field through the static path.
    """
    rng = np.random.default_rng(7)
    volume = rng.random(SHAPE)
    field = smooth_field(rng)

    data = np.stack([volume, np.roll(volume, 1, axis=0)], axis=-1)
    moved_field = np.stack([field, np.roll(field, 1, axis=0)], axis=-1)
    translation = nb.affines.from_matvec(np.eye(3), [1, 0, 0])
    hmc = nt.linear.LinearTransformsMapping([nt.Affine(), nt.Affine(translation)])

    static = resample(img(data), img(field), transforms=hmc, space='target')
    dynamic = resample(img(data), img(moved_field), transforms=hmc)

    # np.roll wraps around the edge, so compare away from the shifted border
    interior = (slice(2, -2), slice(None), slice(None))
    assert_allclose(dynamic[interior], static[interior], atol=1e-5)
    # Sampling the field before head motion gives another answer
    unmoved = resample(img(data), img(np.stack([field] * 2, axis=-1)), transforms=hmc)
    assert not np.allclose(unmoved[interior][..., 1], dynamic[interior][..., 1], atol=1e-3)


def test_jacobian_per_volume():
    """Each volume is multiplied by the Jacobian of its own field, clipped at 0."""
    ramp = np.indices(SHAPE, dtype='f4')[PE_AXIS]
    slopes = [2.0, -4.0, -30.0]  # Hz per voxel along PE; the last folds over
    fields = np.stack([slope * ramp for slope in slopes], axis=-1)
    ones = np.ones((*SHAPE, len(slopes)))

    jac = resample(img(ones), img(fields), jacobian=True)

    expected = np.clip([1 + TRT * slope for slope in slopes], 0, None)
    assert_allclose(jac, np.broadcast_to(expected, jac.shape), atol=1e-5)
    assert_allclose(resample(img(ones), img(fields)), 1.0, atol=1e-6)


def test_jacobian_sampled_after_motion_before_distortion():
    """The Jacobian is the field gradient at the motion-mapped, undistorted coordinates.

    The PE derivative of ``F = a * j**2 + b * i * j`` varies along both i and PE (j),
    so a gradient sampled before head motion, or at the distortion-shifted coordinates,
    gives another answer. Central differences of ``F`` are exact away from the PE edges,
    and the derivative is linear, so linear interpolation is exact.
    """
    a, b, trt = 0.1, 0.2, 0.1  # up to ~4.5 voxels of distortion
    i, j, _ = np.indices(SHAPE, dtype='f4')
    field = a * j**2 + b * i * j

    translations = ([0.0, 0.0, 0.0], [1.5, 0.5, 0.0])
    hmc_xfms = [nb.affines.from_matvec(np.eye(3), t) for t in translations]
    coordinates = np.indices(SHAPE, dtype='f4')

    jac = resample_series(
        np.ones((*SHAPE, 2), dtype='f4'),
        coordinates,
        [(PE_AXIS, trt)] * 2,
        'estimate',
        hmc_xfms,
        np.stack([field] * 2, axis=-1),
        order=1,
        mode='nearest',
        fmap_space='source',
    )

    # Keep motion-mapped coordinates inside the grid, where the gradient is not clamped,
    # and away from the PE edges, where the differences are one-sided
    inside = (slice(0, -2), slice(1, -2), slice(None))
    for vol, t in enumerate(translations):
        moved_i, moved_j = i + t[0], j + t[1]
        expected = 1 + trt * (2 * a * moved_j + b * moved_i)
        assert_allclose(jac[..., vol][inside], expected[inside], rtol=1e-5)


def test_jacobian_matches_spline_gradient():
    """A dynamic field's Jacobian matches the spline gradient of the same static field."""
    bold, _ = epi(RAS_2MM, (10, 10, 10), 'i')
    pe_info = [(0, 0.05), (0, -0.05)]
    field = reconstruct_fieldmap(ramp_coefficients(), bold.slicer[..., 0], nt.Affine())
    static_jac, _ = frame_jacobians(bold, pe_info, ramp_coefficients(), nt.Affine())

    fieldmap = img(np.stack([field.get_fdata()] * 2, axis=-1), bold.affine)
    dynamic = resample_image(
        source=bold,
        target=bold.slicer[..., 0],
        transforms=nt.Affine(),
        fieldmap=fieldmap,
        pe_info=pe_info,
        fieldmap_gradient='estimate',
        order=1,
        mode='nearest',
        fieldmap_space='source',
    )

    assert_allclose(np.asanyarray(dynamic.dataobj), static_jac, atol=1e-5)


@pytest.mark.parametrize('code', ['i', 'i-', 'j', 'j-'])
def test_reoriented_source_and_field(code):
    """A source and its field, stored flipped and passed as stored, match RAS.

    The field is reoriented to the source, whatever its stored orientation.
    """
    rng = np.random.default_rng(3)
    data = rng.random((*SHAPE, 2)).astype('f4')
    fields = np.stack([smooth_field(rng), smooth_field(rng)], axis=-1)

    ras_affine = np.eye(4)
    flip = nb.affines.from_matvec(np.diag([-1, 1, 1]), [SHAPE[0] - 1, 0, 0])
    las_affine = ras_affine @ flip

    # The same physical phase encoding, stored along a flipped i axis
    las_code = {'i': 'i-', 'i-': 'i'}.get(code, code)

    results = []
    for affine, arrays, pe_code in (
        (ras_affine, (data, fields), code),
        (las_affine, (data[::-1], fields[::-1]), las_code),
    ):
        meta = {'PhaseEncodingDirection': pe_code, 'TotalReadoutTime': TRT}
        source = img(arrays[0], affine)
        pe_info = get_pe_info(meta, source)
        stored = img(arrays[1], affine)
        for fieldmap in (stored, nb.as_closest_canonical(stored)):
            out = resample_image(
                source=source,
                target=img(np.zeros(SHAPE), ras_affine),
                transforms=nt.Affine(),
                fieldmap=fieldmap,
                pe_info=pe_info,
                fieldmap_gradient='estimate',
                order=1,
                mode='nearest',
                fieldmap_space='source',
            )
            results.append(np.asanyarray(out.dataobj))

    for result in results[1:]:
        assert_allclose(result, results[0], atol=1e-5)


def test_validation():
    rng = np.random.default_rng(0)
    source = img(rng.random((*SHAPE, 3)))
    field = smooth_field(rng)
    fields = img(np.stack([field] * 3, axis=-1))

    with pytest.raises(ValueError, match=r'must have shape \(12, 14, 10, 3\)'):
        resample(source, img(np.stack([field] * 2, axis=-1)))
    with pytest.raises(ValueError, match=r'must have shape \(12, 14, 10, 3\)'):
        resample(source, img(field))
    shifted = nb.affines.from_matvec(np.eye(3), [2, 0, 0])
    with pytest.raises(ValueError, match='affine does not match'):
        resample(source, img(np.stack([field] * 3, axis=-1), shifted))
    with pytest.raises(ValueError, match='requires fieldmap'):
        resample(source, None)
    with pytest.raises(ValueError, match="takes fieldmap_gradient='estimate' or None"):
        resample_image(
            source=source,
            target=img(np.zeros(SHAPE)),
            transforms=nt.Affine(),
            fieldmap=fields,
            pe_info=[(PE_AXIS, TRT)] * 3,
            fieldmap_gradient=img(np.zeros((*SHAPE, 1, 3))),
            fieldmap_space='source',
        )
    with pytest.raises(ValueError, match='use reconstruct_gradient'):
        resample(source, img(field), jacobian=True, space='target')
    with pytest.raises(ValueError, match='fieldmap_gradient requires fieldmap'):
        resample_image(
            source=source,
            target=img(np.zeros(SHAPE)),
            transforms=nt.Affine(),
            fieldmap=None,
            pe_info=[(PE_AXIS, TRT)] * 3,
            fieldmap_gradient='estimate',
        )


def test_low_level_validation():
    coordinates = np.indices(SHAPE, dtype='f4')
    fields = np.zeros((*SHAPE, 2), dtype='f4')

    for wrong in (fields[..., 0], fields[1:]):
        with pytest.raises(ValueError, match=r'must have shape \(12, 14, 10, 2\)'):
            resample_series(
                np.ones((*SHAPE, 2), dtype='f4'), coordinates, [(PE_AXIS, TRT)] * 2, None,
                None, wrong, fmap_space='source',
            )  # fmt: skip
    with pytest.raises(ValueError, match="takes fieldmap_gradient='estimate' or None"):
        resample_series(
            np.ones((*SHAPE, 2), dtype='f4'), coordinates, [(PE_AXIS, TRT)] * 2,
            np.zeros((*SHAPE, 2, 3), dtype='f4'), None, fields, fmap_space='source',
        )  # fmt: skip
    with pytest.raises(ValueError, match='requires a source-space fieldmap'):
        resample_series(
            np.ones((*SHAPE, 2), dtype='f4'), coordinates, [(PE_AXIS, TRT)] * 2,
            'estimate', None, fields[..., 0],
        )  # fmt: skip
    with pytest.raises(ValueError, match="Unknown fieldmap_gradient 'estimated'"):
        resample_series(
            np.ones((*SHAPE, 2), dtype='f4'), coordinates, [(PE_AXIS, TRT)] * 2,
            'estimated', None, fields, fmap_space='source',  # type: ignore[arg-type]
        )  # fmt: skip
