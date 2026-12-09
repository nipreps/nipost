### Added

- `get_pe_info(metadata, img)` derives per-volume phase-encoding info in the image's voxel axes as
  stored, without reading the data.

### Removed

- `prepare_epi`. Pass the BOLD image as loaded, with `pe_info = get_pe_info(metadata, img)`.

### Deprecated

- `ensure_positive_cosines`, to be removed in 0.5: resampling needs no reorientation.
