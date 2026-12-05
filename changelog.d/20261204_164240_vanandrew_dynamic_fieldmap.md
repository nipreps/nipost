### Added

- `resample_image(fieldmap_space='volume')` applies a dynamic fieldmap: a 4D field on
  the voxel grid of the source, with one volume per source volume, each sampled after
  head motion. With `fieldmap_gradient`, each volume is multiplied by the Jacobian of its
  own field.
- `estimate_gradient()` estimates the gradient of a fieldmap sampled on a voxel grid, in
  Hz/mm along its world axes, for `resample_image(fieldmap_gradient=)`.
