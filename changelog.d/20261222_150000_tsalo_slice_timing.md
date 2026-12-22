### Added

- `correct_slice_timing(source, slice_times, repetition_time=, reference_time=)` interpolates the
  slices of a BOLD series to a common time. It reproduces AFNI's `3dTshift` with its default
  options, as fMRIPrep runs it, without requiring AFNI. The module is adapted from AFNI, partly
  under CC BY 4.0; see `NOTICE`.
