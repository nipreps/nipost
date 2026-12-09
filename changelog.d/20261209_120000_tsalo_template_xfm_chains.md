### Added

- `find_transform_chain(src, dst, transforms)` returns the transforms that resample images from
  one space into another, and their inverse flags, as arguments for `load_transforms()`. It uses
  the shortest chain through the given BIDS-named transforms, following linear transforms
  backwards (inverted) where needed, but never nonlinear ones. If they do not link the two
  spaces, it adds the template-to-template transforms TemplateFlow distributes, and downloads
  only those on the chain; this needs the `bids` extra.
- The bundled `anat` spec has an `all_transforms` group, which collects every image-mode
  transform in the anatomical datatype for `find_transform_chain()`.
