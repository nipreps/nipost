# Changelog

<!-- scriv-insert-here -->

<a id='changelog-0.4.0'></a>
# 0.4.0 — 2026-12-09

This release is mostly bug fixes, but includes a few API changes where the fixes were to
things that could be removed without reducing functionality.

## Added

- `get_pe_info(metadata, img)` derives per-volume phase-encoding info in the image's voxel axes as
  stored, without reading the data.

## Changed

- `resample_image()` raises `ValueError` for inputs it used to accept silently: a `fieldmap`
  without `pe_info` (which disabled distortion correction), more head-motion transforms or
  `pe_info` entries than source volumes, a target-space `fieldmap` or `fieldmap_gradient` off the
  voxel grid of `target`, a non-finite `fieldmap`, and an unknown `fieldmap_space`.

## Fixed

- `nipost.__version__` reports the installed version; in 0.3.0 wheels it was `'0+unknown'`.

- Too few head-motion transforms or `pe_info` entries raise `ValueError` rather than `IndexError`.

- `load_transforms(paths, [flag])` no longer extends the caller's list to one flag per path.

- `resample_image()` and `resample_series()` work inside a running event loop, such as
  Jupyter's, rather than raising `RuntimeError`. Volumes are resampled in a thread pool.

- `resample_image()` output takes its geometry from `target` and its timing from `source`, and
  nothing else from either header: resampling into a mask no longer labels the BOLD series as
  a label image. The header dtype matches `output_dtype`.

- `get_trt()` accepts a `pathlib.Path`, and raises `ValueError` on a fallback that is not
  positive rather than ignoring it.

## Deprecated

- `ensure_positive_cosines`, to be removed in 0.5: resampling needs no reorientation.

## Removed

- `nipost.resampling.resample_series_async()`; use `resample_series()`.

- `prepare_epi`. Pass the BOLD image as loaded, with `pe_info = get_pe_info(metadata, img)`.

## Infrastructure

- Static type checks (`mypy src tests`) run in CI.

<a id='changelog-0.3.0'></a>
# 0.3.0 — 2026-12-08

## Added

- `resample_image(fieldmap_space='source')` applies a dynamic fieldmap: one field per
  source volume, on the voxel grid of the source, each sampled after head motion. With
  `fieldmap_gradient='estimate'`, each volume is multiplied by the Jacobian of its own
  field, from central differences along its phase-encoding axis.

## Changed

- `resample_image()` arguments after `transforms` are keyword-only.

## Removed

- Support for Python 3.12, following SPEC 0.

## Infrastructure

- Tests run in tox environments locked by `uv.lock`, configured in `pyproject.toml`;
  pre-release dependencies are tested weekly; style checks run through pre-commit;
  Dependabot updates dependencies quarterly.

<a id='changelog-0.2.0'></a>
# 0.2.0 — 2026-11-12

## Added

- `nipost.transforms.collapse_transforms` reduces a transform to its fewest
  transforms, merging each run of affines.

- `reconstruct_gradient` evaluates the fieldmap's gradient at the voxels of a target space.

## Changed

- `reconstruct_fieldmap` drops `fmap_reference` and evaluates the splines exactly at
  each target voxel, for any transform, instead of reconstructing on an intermediate
  grid and resampling.

- `resample_image(fieldmap_gradient=...)` replaces `jacobian=`. Each frame is multiplied by
  its own Jacobian, following head motion and its `pe_info`, with fold-over clipped to 0.
  Without a gradient, no intensity modulation is applied.

## Fixed

- Cubic spline reconstruction outside the fieldmap field of view.
  Edge weights were extrapolated from the basis polynomial, rather
  than tapering across the spline support.
  Instead of falling to zero, the reconstructed field would flip
  sign and grow in magnitude.

- Targets with flipped voxel axes (e.g. LAS) no longer receive the field in the
  wrong voxel order.
- Target voxels outside the fieldmap's field of view no longer receive 0 Hz; the
  field tapers smoothly to zero past the coefficient support.

## Removed

- `grid_bspline_weights` and `aligned` are removed from `nipost.fieldmap`.

<a id='changelog-0.1.0'></a>
# 0.1.0 — 2026-10-19

## Added

- `nipost.resample_image()` and related API for resampling images from a raw dataset
  using minimal derivatives.
- `nipost.bids.collect_derivatives()` to perform spec-driven discovery of derivatives
  in a BIDS Derivatives dataset.
