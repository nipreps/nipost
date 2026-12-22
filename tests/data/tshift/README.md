# 3dTshift reference

`tshift_reference.npz` holds synthetic series and their correction by AFNI's `3dTshift`
(AFNI_26.3.18), to test `nipost.correct_slice_timing` without AFNI. Arrays are the values as
stored in the NIfTI files.

| Array                | Input   | Options besides the defaults below              |
| -------------------- | ------- | ----------------------------------------------- |
| `tshift_int16`       | `int16` |                                                 |
| `tshift_dummy_scans` | `int16` | `-ignore 3`                                     |
| `tshift_reversed`    | `int16` | `slice_times` reversed, as for direction `k-`   |
| `tshift_start`       | `int16` | `-tzero 0`                                      |
| `tshift_float32`     | `int16` | input stored as float32                         |
| `tshift_scaled`      | `int16` | input header with `scl_slope` 0.25              |
| `tshift_uint8`       | `uint8` |                                                 |

Each was made with `slice_times` written to `times.1D`:

    3dTshift -prefix out.nii -tpattern @times.1D -TR 0.8s -tzero 0.35 -ignore 0 in.nii

The input has a trend, an oscillation and noise in each voxel, three brighter initial
volumes, and a column of zeros.
