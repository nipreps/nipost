### Added

- `nipost.spaces.find_transform_chain()` finds the shortest chain of transforms between two
  spaces, through a derivatives dataset's own transforms and the template-to-template transforms
  TemplateFlow distributes. Linear transforms may be walked backwards (inverted); nonlinear ones
  may not. `fetch_chain()` downloads the TemplateFlow transforms on a chain and returns arguments
  for `load_transforms()`.
- `nipost.bids.collect_transform_edges()` indexes the image-mode transforms of a
  derivatives dataset for `find_transform_chain()`.
- A `templateflow` extra (`pip install 'nipost[templateflow]'`) for the TemplateFlow
  functions in `nipost.spaces`.
