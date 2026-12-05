"""In-process resampling of BOLD series (ported from fMRIPrep)."""

from __future__ import annotations

import asyncio
import os
from functools import partial

import nibabel as nb
import nitransforms as nt
import numpy as np
from scipy import ndimage as ndi

from nipost._async import worker

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Literal

    from nibabel.spatialimages import SpatialImage

    InterpolationOrder = Literal[0, 1, 2, 3, 4, 5]
    FieldmapSpace = Literal['target', 'volume']
    InterpolationMode = Literal[
        'reflect',
        'grid-mirror',
        'constant',
        'grid-constant',
        'nearest',
        'mirror',
        'wrap',
        'grid-wrap',
    ]


def resample_vol(
    data: np.ndarray,
    coordinates: np.ndarray,
    pe_info: tuple[int, float],
    fieldmap_gradient: np.ndarray | None,
    hmc_xfm: np.ndarray | None,
    fmap_hz: np.ndarray,
    output: np.dtype | np.ndarray | None = None,
    order: InterpolationOrder = 3,
    mode: InterpolationMode = 'grid-constant',
    cval: float = 0.0,
    prefilter: bool = True,
    *,
    fmap_space: FieldmapSpace = 'target',
) -> np.ndarray:
    """Resample a volume at specified coordinates

    This function implements simultaneous head-motion correction and
    susceptibility-distortion correction. It accepts coordinates in
    the source voxel space. It is the responsibility of the caller to
    transform coordinates from any other target space.

    Parameters
    ----------
    data
        The data array to resample
    coordinates
        The first-approximation voxel coordinates to sample from ``data``
        The first dimension should have length ``data.ndim``. The further
        dimensions have the shape of the target array.
    pe_info
        The readout vector in the form of (axis, signed-readout-time)
        ``(1, -0.04)`` becomes ``[0, -0.04, 0]``, which indicates that a
        +1 Hz deflection in the field shifts 0.04 voxels toward the start
        of the data array in the second dimension.
    fieldmap_gradient
        The gradient of the fieldmap with respect to the source voxel index, in Hz
        per voxel, in the space of ``fmap_hz``, with shape ``(*fmap_hz.shape, 3)``.
        Used to calculate the Jacobian determinant of the susceptibility distortion
        in the given volume.
        If ``None``, Jacobian modulation is not applied.
    hmc_xfm
        Affine transformation accounting for head motion from the individual
        volume into the BOLD reference space. This affine must be in VOX2VOX
        form.
    fmap_hz
        The fieldmap, in Hz, in the space given by ``fmap_space``.
    output
        The dtype or a pre-allocated array for sampling into the target space.
        If pre-allocated, ``output.shape == coordinates.shape[1:]``.
    order
        Order of interpolation (default: 3 = cubic)
    mode
        How ``data`` is extended beyond its boundaries. See
        :func:`scipy.ndimage.map_coordinates` for more details.
    cval
        Value to fill past edges of ``data`` if ``mode`` is ``'constant'``.
    prefilter
        Determines if ``data`` is pre-filtered before interpolation.
    fmap_space
        Space of ``fmap_hz`` and ``fieldmap_gradient``: ``'target'``, sampled at
        ``coordinates``, or ``'volume'``, on the voxel grid of ``data``, in the
        undistorted space of this volume before head-motion correction. A ``'volume'``
        field and its gradient are sampled after head motion, with linear interpolation.

    Returns
    -------
    resampled_array
        The resampled array, with shape ``coordinates.shape[1:]``.
    """
    if hmc_xfm is not None:
        # Move image with the head
        coords_shape = coordinates.shape
        coordinates = nb.affines.apply_affine(
            hmc_xfm, coordinates.reshape(coords_shape[0], -1).T
        ).T.reshape(coords_shape)
    else:
        # Copy coordinates to avoid interfering with other calls
        coordinates = coordinates.copy()

    axis, trt = pe_info
    if fmap_space == 'volume':
        # The field of this volume, where the head is in this volume
        vsm = ndi.map_coordinates(fmap_hz, coordinates, order=1, mode='nearest') * trt
    else:
        vsm = fmap_hz * trt
    coordinates[axis, ...] += vsm

    result = ndi.map_coordinates(
        data,
        coordinates,
        output=output,
        order=order,
        mode=mode,
        cval=cval,
        prefilter=prefilter,
    )

    if fieldmap_gradient is not None and fmap_space == 'volume':
        # The field is in the pose of this volume: J = 1 + trt * dF/d(axis),
        # sampled where the field was sampled
        coordinates[axis, ...] -= vsm
        gradient = ndi.map_coordinates(
            fieldmap_gradient[..., axis], coordinates, order=1, mode='nearest'
        )
        jac = 1 + trt * gradient
        result *= np.clip(jac, 0, None)
    elif fieldmap_gradient is not None:
        # Pull the PE step back into the reference pose: J = 1 + trt * g . inv(H)[:, axis]
        step = np.eye(3)[axis] if hmc_xfm is None else np.linalg.inv(hmc_xfm[:3, :3])[:, axis]
        jac = 1 + trt * (fieldmap_gradient @ step.astype('f4'))
        result *= np.clip(jac, 0, None)

    return result


async def resample_series_async(
    data: np.ndarray,
    coordinates: np.ndarray,
    pe_info: list[tuple[int, float]],
    fieldmap_gradient: np.ndarray | None,
    hmc_xfms: list[np.ndarray] | None,
    fmap_hz: np.ndarray,
    output_dtype: np.dtype | str | None = None,
    order: InterpolationOrder = 3,
    mode: InterpolationMode = 'grid-constant',
    cval: float = 0.0,
    prefilter: bool = True,
    max_concurrent: int = min(os.cpu_count(), 12),  # type: ignore[type-var,assignment]
    *,
    fmap_space: FieldmapSpace = 'target',
) -> np.ndarray:
    """Resample a 4D time series at specified coordinates

    This function implements simultaneous head-motion correction and
    susceptibility-distortion correction. It accepts coordinates in
    the source voxel space. It is the responsibility of the caller to
    transform coordinates from any other target space.

    Parameters
    ----------
    data
        The data array to resample
    coordinates
        The first-approximation voxel coordinates to sample from ``data``.
        The first dimension should have length 3.
        The further dimensions determine the shape of the target array.
    pe_info
        A list of readout vectors in the form of (axis, signed-readout-time)
        ``(1, -0.04)`` becomes ``[0, -0.04, 0]``, which indicates that a
        +1 Hz deflection in the field shifts 0.04 voxels toward the start
        of the data array in the second dimension.
    fieldmap_gradient
        The gradient of the fieldmap with respect to the source voxel index, in Hz
        per voxel, with shape ``(*fmap_hz.shape, 3)``. If given, each volume is
        multiplied by its own Jacobian; see :func:`resample_vol`.
    hmc_xfm
        A sequence of affine transformations accounting for head motion from
        the individual volume into the BOLD reference space.
        These affines must be in VOX2VOX form.
    fmap_hz
        The fieldmap, in Hz. For ``fmap_space='target'``, a 3D field sampled to the
        target space. For ``fmap_space='volume'``, a 4D field on the voxel grid of
        ``data``, with one volume per volume of ``data``; see :func:`resample_vol`.
    output_dtype
        The dtype of the output array.
    order
        Order of interpolation (default: 3 = cubic)
    mode
        How ``data`` is extended beyond its boundaries. See
        :func:`scipy.ndimage.map_coordinates` for more details.
    cval
        Value to fill past edges of ``data`` if ``mode`` is ``'constant'``.
    prefilter
        Determines if ``data`` is pre-filtered before interpolation.
    max_concurrent
        Maximum number of volumes to resample concurrently
    fmap_space
        Space of ``fmap_hz`` and ``fieldmap_gradient``, ``'target'`` or ``'volume'``;
        see :func:`resample_vol`.

    Returns
    -------
    resampled_array
        The resampled array, with shape ``coordinates.shape[1:] + (N,)``,
        where N is the number of volumes in ``data``.
    """
    output: np.dtype | None = np.dtype(output_dtype) if output_dtype is not None else None
    n_volumes = data.shape[-1] if data.ndim == 4 else 1
    if fmap_space == 'volume':
        if fmap_hz.ndim != 4 or fmap_hz.shape[-1] != n_volumes:
            raise ValueError(
                f'A volume-space fieldmap must be 4D with {n_volumes} volume(s), '
                f'got shape {fmap_hz.shape}.'
            )
        fmap_vols = list(np.rollaxis(fmap_hz, -1, 0))
        if fieldmap_gradient is not None and fieldmap_gradient.shape != (*fmap_hz.shape, 3):
            raise ValueError(
                f'A volume-space fieldmap gradient must have shape {(*fmap_hz.shape, 3)}, '
                f'got {fieldmap_gradient.shape}.'
            )
        grad_vols = (
            list(np.moveaxis(fieldmap_gradient, -2, 0))
            if fieldmap_gradient is not None
            else [None] * n_volumes
        )
    else:
        fmap_vols = [fmap_hz] * n_volumes
        grad_vols = [fieldmap_gradient] * n_volumes

    if data.ndim == 3:
        return resample_vol(
            data,
            coordinates,
            pe_info[0],
            grad_vols[0],
            hmc_xfms[0] if hmc_xfms else None,
            fmap_vols[0],
            output,
            order,
            mode,
            cval,
            prefilter,
            fmap_space=fmap_space,
        )

    semaphore = asyncio.Semaphore(max_concurrent)

    # Order F ensures individual volumes are contiguous in memory
    # Also matches NIfTI, making final save more efficient
    out_array = np.zeros(coordinates.shape[1:] + data.shape[-1:], dtype=output, order='F')

    tasks = [
        asyncio.create_task(
            worker(
                partial(
                    resample_vol,
                    data=volume,
                    coordinates=coordinates,
                    pe_info=pe_info[volid],
                    fieldmap_gradient=grad_vols[volid],
                    hmc_xfm=hmc_xfms[volid] if hmc_xfms else None,
                    fmap_hz=fmap_vols[volid],
                    output=out_array[..., volid],
                    order=order,
                    mode=mode,
                    cval=cval,
                    prefilter=prefilter,
                    fmap_space=fmap_space,
                ),
                semaphore,
            )
        )
        for volid, volume in enumerate(np.rollaxis(data, -1, 0))
    ]

    await asyncio.gather(*tasks)

    return out_array


def resample_series(
    data: np.ndarray,
    coordinates: np.ndarray,
    pe_info: list[tuple[int, float]],
    fieldmap_gradient: np.ndarray | None,
    hmc_xfms: list[np.ndarray] | None,
    fmap_hz: np.ndarray,
    output_dtype: np.dtype | str | None = None,
    order: InterpolationOrder = 3,
    mode: InterpolationMode = 'grid-constant',
    cval: float = 0.0,
    prefilter: bool = True,
    nthreads: int = 1,
    *,
    fmap_space: FieldmapSpace = 'target',
) -> np.ndarray:
    """Resample a 4D time series at specified coordinates

    This function implements simultaneous head-motion correction and
    susceptibility-distortion correction. It accepts coordinates in
    the source voxel space. It is the responsibility of the caller to
    transform coordinates from any other target space.

    Parameters
    ----------
    data
        The data array to resample
    coordinates
        The first-approximation voxel coordinates to sample from ``data``.
        The first dimension should have length 3.
        The further dimensions determine the shape of the target array.
    pe_info
        A list of readout vectors in the form of (axis, signed-readout-time)
        ``(1, -0.04)`` becomes ``[0, -0.04, 0]``, which indicates that a
        +1 Hz deflection in the field shifts 0.04 voxels toward the start
        of the data array in the second dimension.
    fieldmap_gradient
        The gradient of the fieldmap with respect to the source voxel index, in Hz
        per voxel, with shape ``(*fmap_hz.shape, 3)``. If given, each volume is
        multiplied by its own Jacobian; see :func:`resample_vol`.
    hmc_xfm
        A sequence of affine transformations accounting for head motion from
        the individual volume into the BOLD reference space.
        These affines must be in VOX2VOX form.
    fmap_hz
        The fieldmap, in Hz. For ``fmap_space='target'``, a 3D field sampled to the
        target space. For ``fmap_space='volume'``, a 4D field on the voxel grid of
        ``data``, with one volume per volume of ``data``; see :func:`resample_vol`.
    output_dtype
        The dtype of the output array.
    order
        Order of interpolation (default: 3 = cubic)
    mode
        How ``data`` is extended beyond its boundaries. See
        :func:`scipy.ndimage.map_coordinates` for more details.
    cval
        Value to fill past edges of ``data`` if ``mode`` is ``'constant'``.
    prefilter
        Determines if ``data`` is pre-filtered before interpolation.
    nthreads
        Number of threads to use for parallel resampling
    fmap_space
        Space of ``fmap_hz`` and ``fieldmap_gradient``, ``'target'`` or ``'volume'``;
        see :func:`resample_vol`.

    Returns
    -------
    resampled_array
        The resampled array, with shape ``coordinates.shape[1:] + (N,)``,
        where N is the number of volumes in ``data``.
    """
    return asyncio.run(
        resample_series_async(
            data=data,
            coordinates=coordinates,
            pe_info=pe_info,
            fieldmap_gradient=fieldmap_gradient,
            hmc_xfms=hmc_xfms,
            fmap_hz=fmap_hz,
            output_dtype=output_dtype,
            order=order,
            mode=mode,
            cval=cval,
            prefilter=prefilter,
            max_concurrent=nthreads,
            fmap_space=fmap_space,
        )
    )


def resample_image[T: SpatialImage](
    source: SpatialImage,
    target: T,
    transforms: nt.TransformChain,
    fieldmap: SpatialImage | None,
    pe_info: list[tuple[int, float]] | None,
    fieldmap_gradient: SpatialImage | None = None,
    nthreads: int = 1,
    output_dtype: np.dtype | str | None = 'f4',
    order: InterpolationOrder = 3,
    mode: InterpolationMode = 'grid-constant',
    cval: float = 0.0,
    prefilter: bool = True,
    *,
    fieldmap_space: FieldmapSpace = 'target',
) -> T:
    r"""Resample a 3- or 4D image into a target space, applying head-motion
    and susceptibility-distortion correction simultaneously.

    Parameters
    ----------
    source
        The 3D bold image or 4D bold series to resample.
    target
        An image sampled in the target space.
    transforms
        A nitransforms TransformChain that maps images from the individual
        BOLD volume space into the target space.
    fieldmap
        The fieldmap, in Hz, in the space given by ``fieldmap_space``.
    pe_info
        A list of readout vectors in the form of (axis, signed-readout-time)
        ``(1, -0.04)`` becomes ``[0, -0.04, 0]``, which indicates that a
        +1 Hz deflection in the field shifts 0.04 voxels toward the start
        of the data array in the second dimension.
    fieldmap_gradient
        The gradient of the fieldmap along the ``source`` world axes, in Hz/mm, in the
        space given by ``fieldmap_space``:

        ``'target'``
            Sampled in the target space, with shape ``(*target.shape[:3], 1, 3)``, from
            :func:`~nipost.fieldmap.reconstruct_gradient`, whose ``fmap2epi`` maps
            ``source`` world points to fieldmap points. Each volume is multiplied by
            :math:`J_t = 1 + \tau_t\,\mathbf g\cdot(\tilde H_t^{-1})_{[:,p_t]}`,
            where :math:`\mathbf g` is the gradient with respect to the source voxel
            index and :math:`\tilde H_t` the volume's head motion in voxel coordinates.
        ``'volume'``
            The gradient of each volume's field, on the grid of ``fieldmap``, with shape
            ``(*fieldmap.shape, 3)``, as from :func:`~nipost.fieldmap.estimate_gradient`.
            Each volume is multiplied by :math:`J_t = 1 + \tau_t\,\partial_{p_t} F_t`,
            sampled with the field.

        :math:`(p_t, \tau_t)` is the volume's ``pe_info``, and the Jacobian is clipped
        at 0. If ``None``, no modulation is applied. Requires ``fieldmap``.
    nthreads
        Number of threads to use for parallel resampling
    output_dtype
        The dtype of the output array.
    order
        Order of interpolation (default: 3 = cubic)
    mode
        How ``data`` is extended beyond its boundaries. See
        :func:`scipy.ndimage.map_coordinates` for more details.
    cval
        Value to fill past edges of ``data`` if ``mode`` is ``'constant'``.
    prefilter
        Determines if ``data`` is pre-filtered before interpolation.
    fieldmap_space
        Space of ``fieldmap``:

        ``'target'``
            A 3D field sampled in the target space, used for every volume.
        ``'volume'``
            A 4D field on the voxel grid of ``source``, with one volume per volume of
            ``source``, each in the undistorted space of that volume before head-motion
            correction, as from a dynamic fieldmap estimation. Each volume's field is
            sampled after head motion. If ``source`` was reoriented, for example with
            :func:`~nipost.epi.ensure_positive_cosines`, ``fieldmap`` and
            ``fieldmap_gradient`` must be reoriented the same way.

    Returns
    -------
    resampled_bold
        The BOLD series resampled into the target space
    """
    if fieldmap_gradient is not None and fieldmap is None:
        raise ValueError('fieldmap_gradient requires fieldmap')
    if fieldmap_space == 'volume':
        if fieldmap is None:
            raise ValueError("fieldmap_space='volume' requires fieldmap")
        n_volumes = source.shape[3] if source.ndim > 3 else 1
        if (
            fieldmap.ndim != 4
            or fieldmap.shape[:3] != source.shape[:3]
            or fieldmap.shape[3] != n_volumes
            or not np.allclose(fieldmap.affine, source.affine, atol=1e-4)
        ):
            raise ValueError(
                "A fieldmap with fieldmap_space='volume' must be on the voxel grid of "
                f'source, with one volume per source volume ({n_volumes}); '
                f'got shape {fieldmap.shape}.'
            )
        if fieldmap_gradient is not None and (
            fieldmap_gradient.shape != (*fieldmap.shape, 3)
            or not np.allclose(fieldmap_gradient.affine, fieldmap.affine, atol=1e-4)
        ):
            raise ValueError(
                "A fieldmap_gradient with fieldmap_space='volume' must be on the voxel grid "
                f'of fieldmap, with shape {(*fieldmap.shape, 3)}; '
                f'got shape {fieldmap_gradient.shape}.'
            )

    if not isinstance(transforms, nt.TransformChain):
        transforms = nt.TransformChain([transforms])
    if isinstance(transforms[-1], nt.linear.LinearTransformsMapping):
        transform_list, hmc = transforms[:-1], transforms[-1]
    else:
        if any(isinstance(xfm, nt.linear.LinearTransformsMapping) for xfm in transforms):
            classes = [xfm.__class__.__name__ for xfm in transforms]
            raise ValueError(f'HMC transforms must come last. Found sequence: {classes}')
        transform_list: list = transforms.transforms  # type: ignore[no-redef]
        hmc = []

    # Retrieve the RAS coordinates of the target space
    coordinates = nt.base.SpatialReference.factory(target).ndcoords.astype('f4')

    # We will operate in voxel space, so get the source affine
    vox2ras = source.affine
    ras2vox = np.linalg.inv(vox2ras)
    # Transform RAS2RAS head motion transforms to VOX2VOX
    hmc_xfms = [ras2vox @ xfm.matrix @ vox2ras for xfm in hmc]

    # After removing the head-motion transforms, add a mapping from boldref
    # world space to voxels. This new transform maps from world coordinates
    # in the target space to voxel coordinates in the source space.
    ref2vox = nt.TransformChain(transform_list + [nt.Affine(ras2vox)])
    mapped_coordinates = ref2vox.map(coordinates)

    # Some identities to reduce special casing downstream
    if fieldmap is None:
        fieldmap = nb.Nifti1Image(np.zeros(target.shape[:3], dtype='f4'), target.affine)
    if pe_info is None:
        pe_info = [(0, 0) for _ in range(source.shape[-1])]
    # Hz/mm along the source world axes -> Hz per source voxel
    gradient = None
    if fieldmap_gradient is not None:
        g_mm = fieldmap_gradient.get_fdata(dtype='f4')
        if fieldmap_space == 'target':
            g_mm = g_mm[..., 0, :]
        gradient = g_mm @ vox2ras[:3, :3].astype('f4')

    resampled_data = resample_series(
        data=source.get_fdata(dtype='f4'),
        coordinates=mapped_coordinates.T.reshape((3, *target.shape[:3])),
        pe_info=pe_info,
        fieldmap_gradient=gradient,
        hmc_xfms=hmc_xfms,
        fmap_hz=fieldmap.get_fdata(dtype='f4'),
        output_dtype=output_dtype,
        nthreads=nthreads,
        order=order,
        mode=mode,
        cval=cval,
        prefilter=prefilter,
        fmap_space=fieldmap_space,
    )
    resampled_img = target.__class__(resampled_data, target.affine, target.header)
    resampled_img.set_data_dtype('f4')
    # Preserve zooms of additional dimensions
    resampled_img.header.set_zooms(target.header.get_zooms()[:3] + source.header.get_zooms()[3:])

    return resampled_img
