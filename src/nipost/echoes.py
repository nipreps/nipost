"""Combination of multi-echo series (ported from fMRIPost)."""

from __future__ import annotations

import numpy as np

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Sequence

    from nibabel.spatialimages import SpatialImage


def combine_echoes[T: SpatialImage](
    echoes: Sequence[T],
    weights: SpatialImage,
    *,
    weight_volumes: Sequence[int] | None = None,
) -> T:
    r"""Combine the echoes of a multi-echo image with per-voxel weights.

    Evaluates :math:`\sum_e w_e S_e / \sum_e w_e`, where :math:`S_e` is the signal of echo
    :math:`e` and :math:`w_e` its weight, e.g., from tedana's optimal combination.
    Dividing by the sum of the weights restores weights that sum to 1 after
    interpolation, which mixes voxels with and without weights at the edge of the brain.

    Parameters
    ----------
    echoes
        The 3D image or 4D series of each echo, all on the same grid. Echoes are read one
        at a time and not cached, so for images on disk, only one is in memory at once.
        An echo is ignored where its weight is 0, even if its signal is not finite.
    weights
        A 4D image with one volume of weights per echo, on the voxel grid of ``echoes``.
        Weights must be finite and not negative. Weights are estimated in the BOLD
        reference space, and combining echoes there matches fMRIPrep. Combining them in
        another space is experimental: resample the weights there with linear
        interpolation (``order=1``), as cubic interpolation can make them negative.
    weight_volumes
        The volume of ``weights`` that belongs to each of ``echoes``
        (default: the volumes are in the order of ``echoes``).

    Returns
    -------
    combined
        The combined image, as float32, with the shape, affine and header of the first
        echo. It is 0 where every weight is 0.

    Raises
    ------
    ValueError
        If there are no echoes, the weights do not have a volume for each echo or are
        negative or not finite, or the images are not on the same grid.

    Examples
    --------
    >>> import nibabel as nb
    >>> echoes = [nb.Nifti1Image(np.full((2, 2, 2), s, 'f4'), np.eye(4)) for s in (100, 60)]
    >>> weights = nb.Nifti1Image(np.full((2, 2, 2, 2), [0.25, 0.75], 'f4'), np.eye(4))
    >>> float(combine_echoes(echoes, weights).dataobj[0, 0, 0])
    70.0
    """
    if not echoes:
        raise ValueError('At least one echo is required.')

    first = echoes[0]
    if first.ndim not in (3, 4):
        raise ValueError(f'Echoes must be 3D or 4D; got shape {first.shape}.')

    for echo in echoes[1:]:
        if echo.shape != first.shape or not np.allclose(echo.affine, first.affine, atol=1e-4):
            raise ValueError(
                f'All echoes must have the shape and affine of the first, {first.shape}; '
                f'got shape {echo.shape}.'
            )

    if (
        weights.ndim != 4
        or weights.shape[:3] != first.shape[:3]
        or not np.allclose(weights.affine, first.affine, atol=1e-4)
    ):
        raise ValueError(
            'weights must be 4D, on the voxel grid of the echoes, with shape '
            f'{first.shape[:3]} and their affine; got shape {weights.shape}.'
        )

    n_volumes = weights.shape[3]
    if weight_volumes is None:
        if n_volumes != len(echoes):
            raise ValueError(
                f'Expected {len(echoes)} volumes of weights, one per echo; got {n_volumes}.'
            )

        weight_volumes = range(n_volumes)
    elif len(weight_volumes) != len(echoes):
        raise ValueError(
            f'Expected {len(echoes)} weight_volumes, one per echo; got {len(weight_volumes)}.'
        )
    elif (
        # bool is an int, but would index as a mask
        any(isinstance(v, bool) or not isinstance(v, int | np.integer) for v in weight_volumes)
        or len(set(weight_volumes)) != len(echoes)
        or not set(weight_volumes) <= set(range(n_volumes))
    ):
        raise ValueError(
            f'weight_volumes must be distinct integers from 0 to {n_volumes - 1}, the volumes '
            f'of weights; got {list(weight_volumes)}.'
        )

    weight_data = weights.get_fdata(dtype='f4', caching='unchanged')
    if not np.isfinite(weight_data).all() or (weight_data < 0).any():
        raise ValueError('weights must be finite and not negative.')

    # Order F matches NIfTI, as in resample_series
    combined = np.zeros(first.shape, dtype='f4', order='F')
    total = np.zeros(first.shape[:3], dtype='f4', order='F')
    # Broadcasts weights over the volumes of a series
    time_axis = (np.newaxis,) * (first.ndim - 3)
    for echo, volume in zip(echoes, weight_volumes, strict=True):
        weight = weight_data[..., volume]
        total += weight
        # 0 * NaN is NaN, so leave out voxels without weight
        used = weight > 0
        signal = echo.get_fdata(dtype='f4', caching='unchanged')
        combined[used] += signal[used] * weight[used][..., *time_axis]
        del signal  # Before the next echo is read

    has_weight = total > 0
    combined[has_weight] /= total[has_weight][..., *time_axis]

    combined_img = first.__class__(combined, first.affine, first.header)
    combined_img.set_data_dtype('float32')
    return combined_img
