"""Slice-timing correction (adapted from AFNI's ``3dTshift``).

Portions adapted from AFNI (https://github.com/afni/afni), files ``3dTshift.c``,
``thd_shift2.c``, ``thd_detrend.c`` and ``csfft.c``. Major portions of AFNI are copyrighted
by the Medical College of Wisconsin, 1994-2000, and are released under the Creative Commons
Attribution License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/); later work
by the National Institutes of Health is in the public domain.

Changes from AFNI: rewritten in Python with array operations; only Fourier interpolation
of linearly detrended series is implemented; slices may be on any axis.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import nibabel as nb
import numpy as np
from scipy import fft

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any, Literal

    from nibabel.spatialimages import SpatialImage

    SliceEncodingDirection = Literal['i', 'i-', 'j', 'j-', 'k', 'k-']

# 3dTshift leaves alone slices that are off by less than this fraction of a TR
MIN_SHIFT = 0.001
# 3dTshift refuses to interpolate fewer volumes
MIN_VOLUMES = 5


def _fft_length(n: int) -> int:
    """Find the smallest even length >= n with at most one factor each of 3 and 5.

    >>> [_fft_length(n) for n in (9, 17, 49, 128, 387)]
    [10, 20, 60, 128, 480]
    """
    return min(odd * 2 ** max(1, math.ceil(math.log2(n / odd))) for odd in (1, 3, 5, 15))


def _shift_series(series: np.ndarray, shift: float, n_fft: int) -> np.ndarray:
    """Interpolate float32 series, voxels by time, ``shift`` samples later."""
    n_volumes = series.shape[1]
    limits = series.min(axis=1, keepdims=True), series.max(axis=1, keepdims=True)

    # Remove the linear trend, so that zero-padding adds no steps at the ends
    index = np.arange(n_volumes, dtype='f8')
    centered = index - index.mean()
    slope = (series @ centered / (centered @ centered))[:, np.newaxis]
    mean = series.mean(axis=1, dtype='f8', keepdims=True)
    trend = (mean + slope * centered).astype('f4')
    residual = series - trend
    residual_limits = residual.min(axis=1, keepdims=True), residual.max(axis=1, keepdims=True)

    phase = np.exp(2j * np.pi * shift * np.arange(n_fft // 2 + 1) / n_fft).astype('c8')
    shifted = fft.irfft(fft.rfft(residual, n_fft, axis=1) * phase, n_fft, axis=1)

    # Interpolation may not overshoot the residuals, nor the original series
    return np.clip(np.clip(shifted[:, :n_volumes], *residual_limits) + trend, *limits)


def correct_slice_timing[T: SpatialImage](
    source: T,
    slice_times: Sequence[float],
    *,
    repetition_time: float,
    reference_time: float,
    slice_encoding_direction: SliceEncodingDirection = 'k',
    dummy_scans: int = 0,
    round_integers: bool = True,
    nthreads: int = 1,
) -> T:
    """Interpolate the slices of a BOLD series to a common time within each volume.

    Reproduces AFNI's ``3dTshift`` with its default options, as fMRIPrep runs it. Each
    voxel's series is linearly detrended, shifted by Fourier interpolation, limited to its
    original range and retrended.

    Parameters
    ----------
    source
        The 4D BOLD series, before any resampling. It is not modified.
    slice_times
        The acquisition time of each slice within the volume, in seconds: the BIDS
        ``SliceTiming``, as given in the metadata.
    repetition_time
        The time between volumes, in seconds. The header's value is not used.
    reference_time
        The time within the volume to interpolate to, in seconds. fMRIPrep uses
        ``round(first + frac * (last - first), 3)``, where ``first`` and ``last`` are the
        earliest and latest of ``slice_times`` and ``frac`` is ``--slice-time-ref``
        (default: 0.5).
    slice_encoding_direction
        The voxel axis of the slices, as BIDS ``SliceEncodingDirection``. With ``-``, the
        first of ``slice_times`` belongs to the last slice.
    dummy_scans
        Number of initial volumes to leave as they are, and out of the interpolation.
    round_integers
        Whether to round the result to the precision of ``source`` if it stores uint8 or
        int16 without an intercept, as ``3dTshift`` does. Otherwise, the result is not
        rounded.
    nthreads
        Number of threads to use for parallel interpolation.

    Returns
    -------
    corrected
        The corrected series, with the affine and header of ``source``. The data type is
        float32, or that of ``source`` if it is rounded and ``source`` is not scaled. In a
        NIfTI header, ``toffset`` is ``reference_time`` and the slice timing is cleared.

    Raises
    ------
    ValueError
        If ``source`` is not 4D, there is not one slice time per slice, a time is not
        between 0 and ``repetition_time``, or fewer than 5 volumes remain after
        ``dummy_scans``.

    Examples
    --------
    >>> import nibabel as nb
    >>> series = np.zeros((2, 2, 2, 10), dtype='f4')
    >>> series[:] = np.arange(10)
    >>> bold = nb.Nifti1Image(series, np.eye(4))
    >>> stc = correct_slice_timing(bold, [0, 1], repetition_time=2, reference_time=0.5)
    >>> stc.shape, float(stc.header['toffset'])
    ((2, 2, 2, 10), 0.5)
    """
    if source.ndim != 4:
        raise ValueError(f'source must be 4D; got shape {source.shape}.')

    if slice_encoding_direction not in ('i', 'i-', 'j', 'j-', 'k', 'k-'):
        raise ValueError(f'Unknown slice_encoding_direction: {slice_encoding_direction!r}.')

    axis = 'ijk'.index(slice_encoding_direction[0])
    # float32, as in AFNI, which decides whether shifts of MIN_SHIFT are applied
    tr, tzero = np.float32(repetition_time), np.float32(reference_time)
    times = np.asarray(slice_times, dtype='f4')
    if times.shape != (source.shape[axis],):
        raise ValueError(
            f'Expected {source.shape[axis]} slice_times, one per slice along '
            f'{slice_encoding_direction[0]!r}; got {times.size}.'
        )

    # Written so that NaNs fail
    if not (np.isfinite(tr) and tr > 0):
        raise ValueError(f'repetition_time must be positive; got {repetition_time}.')

    if not np.all((times >= 0) & (times <= tr)):
        raise ValueError(
            f'slice_times must be between 0 and repetition_time, {repetition_time} s; got '
            f'{times.min():g} to {times.max():g} s.'
        )

    if not 0 <= tzero <= tr:
        raise ValueError(
            f'reference_time must be between 0 and repetition_time, {repetition_time} s; got '
            f'{reference_time} s.'
        )

    n_volumes = source.shape[3]
    if dummy_scans < 0 or n_volumes - dummy_scans < MIN_VOLUMES:
        raise ValueError(
            f'At least {MIN_VOLUMES} volumes are required after dummy_scans; got '
            f'{n_volumes} volumes and {dummy_scans} dummy_scans.'
        )

    if slice_encoding_direction.endswith('-'):
        times = times[::-1]

    # The stored type and scaling; an array in memory has no scaling
    dataobj: Any = source.dataobj
    stored_dtype = np.dtype(dataobj.dtype)
    scale = float(getattr(dataobj, 'slope', 1))
    intercept = float(getattr(dataobj, 'inter', 0))
    is_scaled = (scale, intercept) != (1, 0)
    quantize = round_integers and stored_dtype in (np.uint8, np.int16) and intercept == 0

    data = (
        source.get_fdata(dtype='f4', caching='unchanged') if is_scaled else np.asanyarray(dataobj)
    )
    # Order F matches NIfTI, as in resample_series
    corrected = np.empty(
        source.shape,
        dtype=stored_dtype if quantize and not is_scaled else 'f4',
        order='F',
    )
    in_slices, out_slices = np.moveaxis(data, axis, 0), np.moveaxis(corrected, axis, 0)
    # The padding of 3dTshift, which counts the dummy scans
    n_fft = _fft_length(n_volumes + 4)

    def correct_slice(index: int) -> None:
        shift = float((tzero - times[index]) / tr)
        if abs(shift) < MIN_SHIFT:
            out_slices[index] = in_slices[index]
            return

        # A copy, to leave the source alone
        block = np.array(in_slices[index], dtype='f4')
        series = block[..., dummy_scans:]
        result = _shift_series(series.reshape(-1, series.shape[-1]), shift, n_fft)
        if quantize:
            result = np.rint(result / scale) * scale

        block[..., dummy_scans:] = result.reshape(series.shape)
        out_slices[index] = block

    with ThreadPoolExecutor(max_workers=nthreads) as pool:
        # Consume the results, to re-raise any exception from the workers
        list(pool.map(correct_slice, range(len(times))))

    corrected_img = source.__class__(corrected, source.affine, source.header)
    corrected_img.set_data_dtype(corrected.dtype)
    header = corrected_img.header
    if isinstance(header, nb.Nifti1Header):
        per_second = {'msec': 1e3, 'usec': 1e6}.get(header.get_xyzt_units()[1], 1)
        header['toffset'] = reference_time * per_second
        # The slices are no longer offset in time
        for field in ('slice_code', 'slice_duration', 'slice_start', 'slice_end'):
            header[field] = 0

    return corrected_img
