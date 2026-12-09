### Fixed

- `get_trt()` accepts a `pathlib.Path`, and raises `ValueError` on a fallback that is not
  positive rather than ignoring it.
