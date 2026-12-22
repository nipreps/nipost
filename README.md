# nipost

**nipost** is a standalone library for one-shot resampling of fMRIPrep _minimal
derivatives_ into a target space. It combines head-motion correction (HMC),
susceptibility distortion correction (SDC), and spatial normalization in a
**single interpolation step**, avoiding accumulation of interpolation errors
that would occur if each transform were applied sequentially.

## Installation

```bash
pip install nipost
```

For BIDS derivative discovery (`collect_derivatives`, `collect_fieldmaps`):

```bash
pip install 'nipost[bids]'
```

**Requires Python ≥ 3.13.**

## Quick start

```python
import nibabel as nb
from nipost import (
    combine_echoes,
    get_pe_info,
    load_transforms,
    reconstruct_fieldmap,
    reconstruct_gradient,
    resample_image,
)
from nipost.bids import collect_derivatives, collect_fieldmaps
from nipost.bids.spec import load_spec

# 1. Discover derivatives from an fMRIPrep output directory
fmaps = collect_fieldmaps(deriv_root, entities={'subject': subject})
func = collect_derivatives(
    deriv_root,
    spec=load_spec('func'),
    entities=bold_entities,
    params={'fmapid': list(fmaps['fieldmaps'])},
)
anat = collect_derivatives(
    deriv_root,
    spec=load_spec('anat'),
    entities={'subject': subject},
    params={'space': ['MNI152NLin2009cAsym']},
)

# 2. Build transform chains (HMC → boldref→anat → anat→std)
transforms = func['transforms']
anat2std_xfm = anat['transforms']['MNI152NLin2009cAsym']['forward']

# fMRIPrep's --bold-coreg-level decides whether each run is coregistered to
# the anatomical reference directly, or via a shared session/subject boldref
# template. Select whichever chain the dataset provides.
run2anat_xfms = next(
    [transforms[k] for k in xfmset]
    for xfmset in [
        ['run2anat'],
        ['run2session', 'session2anat'],
        ['run2subject', 'subject2anat'],
    ]
    if all(k in transforms for k in xfmset)
)

run2std = load_transforms(
    [transforms['hmc'], *run2anat_xfms, anat2std_xfm],
    inverse=[False],
)

# Phase-encoding info for the BOLD series, in its voxel axes as stored
bold = nb.load(bold_file)
pe_info = get_pe_info(bold_metadata, bold)

# 3. Reconstruct the fieldmap (B-Spline coefficients → Hz image in target space)
# and its gradient, which drives the per-frame susceptibility Jacobian
# The run's fieldmap is the ID whose entry found a transform; none means SDC was skipped
fmap_std = grad_std = None
fmapid, fmap_xfms = next(((k, v) for k, v in func['fmap_transforms'].items() if v), (None, None))
if fmapid is not None:
    fmap2std = load_transforms(
        [fmap_xfms['run2fmap'], *run2anat_xfms, anat2std_xfm],
        inverse=[True, *[False] * (len(run2anat_xfms) + 1)],
    )
    # 'coeffs' is a list: one entry per B-Spline level.
    coeffs = [nb.load(path) for path in fmaps['fieldmaps'][fmapid]['coeffs']]
    fmap_std = reconstruct_fieldmap(coeffs, target, fmap2std)
    fmap2epi = load_transforms([fmap_xfms['run2fmap']], inverse=[True])
    grad_std = reconstruct_gradient(coeffs, target, fmap2std, fmap2epi)

# 4. Resample BOLD in one shot — HMC + SDC + normalization simultaneously
bold_mni = resample_image(
    source=bold,
    target=target,
    transforms=run2std,
    fieldmap=fmap_std,
    fieldmap_gradient=grad_std,
    pe_info=pe_info,
)
```

### Dynamic fieldmaps

A dynamic fieldmap has one field per BOLD volume, on the voxel grid of the BOLD series,
each in the undistorted space of that BOLD volume before head-motion correction. Pass it
with `fieldmap_space='source'`, and each volume's field is sampled after head motion.
For Jacobian modulation, pass `fieldmap_gradient='estimate'`: the derivative of each
volume's field along its phase-encoding axis is estimated by central differences. The
fieldmap is reoriented to match the BOLD series:

```python
bold_mni = resample_image(
    source=bold,
    target=target,
    transforms=run2std,
    fieldmap=nb.load(dynamic_fmap_file),
    pe_info=pe_info,
    fieldmap_gradient='estimate',
    fieldmap_space='source',
)
```

### Multi-echo series

`combine_echoes` averages the echoes of a multi-echo series with per-voxel weights, such as
the optimal-combination weights that tedana's `t2smap` writes (since version 26.2.0): a 4-D
image with one volume per echo. The weights here are on the grid of the run's BOLD reference.
The echoes can be combined before or after they are resampled into the target space. The two
examples continue from the quick start; `echo_files` are the raw echoes, in the order of the
weights, and `pe_info` applies to all of them.

#### Combine in the BOLD reference space (recommended)

This is what fMRIPrep does. Head-motion and distortion correction resample each echo onto the
BOLD reference, where the echoes are combined. Coregistration and normalization then resample
the combined series, so the data are interpolated twice:

```python
echoes = [nb.load(path) for path in echo_files]
weights = nb.load(weights_file)
boldref = nb.load(func['boldrefs']['run'])

# 1. HMC + SDC: resample each echo onto the BOLD reference
fmap_boldref = grad_boldref = None
if fmapid is not None:
    fmap_boldref = reconstruct_fieldmap(coeffs, boldref, fmap2epi)
    grad_boldref = reconstruct_gradient(coeffs, boldref, fmap2epi, fmap2epi)

run2boldref = load_transforms([transforms['hmc']], inverse=[False])
echoes_boldref = [
    resample_image(
        source=echo,
        target=boldref,
        transforms=run2boldref,
        fieldmap=fmap_boldref,
        fieldmap_gradient=grad_boldref,
        pe_info=pe_info,
    )
    for echo in echoes
]

# 2. Combine the echoes
combined_boldref = combine_echoes(echoes_boldref, weights)

# 3. Coregistration + normalization: resample the combined series
boldref2std = load_transforms([*run2anat_xfms, anat2std_xfm], inverse=[False])
combined_std = resample_image(
    source=combined_boldref,
    target=target,
    transforms=boldref2std,
    fieldmap=None,
    pe_info=None,
)
```

#### Combine in the target space (experimental)

Each echo is resampled into the target space in one shot, as in the quick start, and the
echoes are combined there. The data are interpolated once, but the weights must be resampled
too. Use linear interpolation for them (`order=1`): cubic interpolation can make weights
negative. The result differs from that of combining in the BOLD reference space, and which is
better is still being evaluated (see [#29](https://github.com/nipreps/nipost/issues/29)):

```python
echoes = [nb.load(path) for path in echo_files]
weights = nb.load(weights_file)

# 1. HMC + SDC + coregistration + normalization: resample each echo into the target space
echoes_std = [
    resample_image(
        source=echo,
        target=target,
        transforms=run2std,
        fieldmap=fmap_std,
        fieldmap_gradient=grad_std,
        pe_info=pe_info,
    )
    for echo in echoes
]

# 2. Resample the weights, which need no head-motion or distortion correction
boldref2std = load_transforms([*run2anat_xfms, anat2std_xfm], inverse=[False])
weights_std = resample_image(
    source=weights,
    target=target,
    transforms=boldref2std,
    fieldmap=None,
    pe_info=None,
    order=1,
)

# 3. Combine the echoes
combined_std = combine_echoes(echoes_std, weights_std)
```

## API reference

### Core (no optional dependencies)

| Symbol                           | Description                                                                                     |
| -------------------------------- | ----------------------------------------------------------------------------------------------- |
| `nipost.resample_image`          | Resample a 3-/4-D BOLD image into a target space, applying HMC + SDC in one interpolation pass. |
| `nipost.combine_echoes`          | Combine the echoes of a multi-echo image with per-voxel weights.                                |
| `nipost.reconstruct_fieldmap`    | Evaluate B-Spline fieldmap coefficients at the voxels of a target space.                        |
| `nipost.reconstruct_gradient`    | Evaluate the fieldmap gradient at the voxels of a target space.                                 |
| `nipost.load_transforms`         | Load a series of transform files and compose them into a `nitransforms` chain.                  |
| `nipost.get_trt`                 | Derive the total readout time from BIDS sidecar metadata.                                       |
| `nipost.get_pe_info`             | Derive per-volume phase-encoding info from BIDS metadata, in the image's voxel axes.            |
| `nipost.ensure_positive_cosines` | Deprecated: reorient an image so all direction cosines are positive.                            |

### `nipost[bids]` extra

Requires `pybids`, `niworkflows`, and `msgspec[yaml]`.

| Symbol                             | Description                                                                                |
| ---------------------------------- | ------------------------------------------------------------------------------------------ |
| `nipost.bids.collect_derivatives`  | Spec-driven discovery of fMRIPrep derivatives (images, transforms).                        |
| `nipost.bids.collect_fieldmaps`    | Collect B-Spline fieldmap derivatives, grouped by fieldmap ID under the spec's group name. |
| `nipost.bids.spec.load_spec`       | Load a bundled spec (`"anat"` / `"func"` / `"fmap"`) or a spec file.                       |
| `nipost.bids.sanitize_space`       | Convert TemplateFlow cohort syntax to a BIDS entity value.                                 |
| `nipost.bids.sanitize_fieldmap_id` | Convert an fMRIPrep fieldmap ID to a BIDS `fmapid` value.                                  |
| `nipost.bids.spec.Spec`            | A spec: a mapping of group names to `Group`s. Alias for `dict[str, Group]`.                |
| `nipost.bids.spec.Group`           | A named group of queries, optionally indexed by a parameter via `per`.                    |
| `nipost.bids.spec.Query`           | A single named lookup: entity alternatives, result shape, and caller-entity scope.         |
| `nipost.bids.spec.Ordered`         | The `multi` variant declaring an ordering axis: `Ordered(order='label')`.                  |

The four schema types are what you construct when building a spec in Python
rather than loading YAML. The `multi`/`order` rules are enforced either way; the
non-emptiness of `entities` and `queries` is a decode-time constraint, so an
empty one built in Python is accepted and simply collects nothing:

```python
from nipost.bids.spec import Group, Ordered, Query

spec = {
    'anat': Group(
        queries={
            'tpms': Query(
                entities=[{'suffix': 'probseg', 'label': ['GM', 'WM', 'CSF']}],
                multi=Ordered(order='label'),
            )
        }
    )
}
```

### Spec schema

A spec is a mapping of group names you choose to groups of named queries. A
group may declare `per: <param>`, which runs its queries once per value of
that parameter and nests the results under each value. The bundled specs are
YAML; `load_spec` reads any path, and a JSON spec file works too, JSON being
valid YAML.

```yaml
# illustrative: one plain group and one indexed group
example_images:
  queries:
    session:
      entities:
        - space: session
          suffix: boldref
      scope: [subject, session]
    tpms:
      entities:
        - suffix: probseg
          label: [GM, WM, CSF]
      multi: { order: label }
transforms:
  per: space
  queries:
    forward:
      entities:
        - from: T1w
          to: "{space}"
          suffix: xfm
```

- **`per`** — the name of a parameter the group iterates over; a group that
  declares it requires it in `params`, or a `TypeError` is raised.
  `params[per]` accepts `None` (no iterations, the group's result is `{}`),
  a scalar (one iteration, keyed by that value, including strings),
  or any other iterable (one iteration per member, keyed by the member, `None` included).
  Every requested value is a key in the result, including for queries that
  find nothing (`{}`).
- **`entities`** — a sequence of entity dicts describing one logical item under
  different naming schemes. The first alternative that matches anything is used.
  Put the current naming first.
  - **Entity values** — `null` means the entity must be **absent**; omit the key
    to leave it unconstrained.
    A plain value (string, number) requires the entity value to match exactly.
    A sequence of values requires the entity to match one of the values exactly.
    Sequences may contain `null` to match files that omit the entity.
    A `"{name}"`-shaped string is a parameter reference, substituted verbatim,
    and this may be a single value or a member of a sequence,
    except for an ordering entity (see `multi`, below).
  - **Placeholder values** — If `"{name}"` is used, then `"name"` must appear in
    the `params` dict passed to `collect_derivatives`.
    The values passed to `params` may be `None`, a single value, or,
    in the case of a group's `per` parameter, an iterable of values.
    Members of the `bids.layout.Query` class are also accepted at this time,
    except in a group's `per` parameter (where they raise `TypeError`),
    and are passed through to PyBIDS, but this behavior is not guaranteed
    and may stop operating if nipost adopts a different query engine.
    If you depend on this behavior, please open an issue to discuss your use case.
- **`multi`** — the cardinality of the query result.
  `multi: false` or absent indicates a scalar path, and more than one match
  raises an error; no match omits the key.
  `multi: true` indicates an unordered list, natural-sorted by path;
  no match omits the key (rather than giving `[]`).
  `multi: {order: <entity>}` gives one path per value that entity is declared with,
  in that order; two files sharing a value is an error,
  and a declared value with no match omits the key.
  The ordering axis may not contain a placeholder value.
  Axis values are coerced to the type PyBIDS parsed the entity as, so a `run`
  axis may be declared `[1, 2]` or `['01', '02']` interchangeably.
- **`scope`** — allowlist of caller-supplied entity names the query accepts;
  everything else the caller passed is dropped. Omit it to accept all. Needed
  for derivatives written once per session or subject, which carry no run-level
  entities.

Parameter values are used verbatim, for matching and for output keys alike.
Apply `nipost.bids.sanitize_space` to a TemplateFlow cohort string
(`MNI152NLin6Asym:cohort-1` → `MNI152NLin6Asym+1`) or
`nipost.bids.sanitize_fieldmap_id` to an fMRIPrep fieldmap ID before passing
them.

The bundled `func` spec has a `boldrefs` group (`hmc`, `run`, `session`,
`subject`), a `transforms` group (`hmc`, `run2anat`, `run2session`,
`run2subject`, `session2anat`, `subject2anat`), and a `fmap_transforms` group
(`per: fmapid`, query `run2fmap`) keyed by fieldmap ID. Absent items omit
their key. Pass the fieldmap IDs from `collect_fieldmaps`' result as
`params={'fmapid': ...}` to collect each run's fieldmap transform, or
`params={'fmapid': None}` to skip `fmap_transforms` entirely.

## Python version support

nipost supports Python ≥ 3.13.

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.
