"""Find chains of transforms between named spaces

A BIDS transform named ``from-<X>_to-<Y>_mode-image_xfm`` resamples an image in space X
onto a grid in space Y. TemplateFlow names the same thing ``tpl-<Y>_from-<X>``.
Both are a link ``X -> Y`` in a chain.

A chain from a derivatives dataset's own spaces (e.g. ``T1w``) to a space it was not
normalized to (e.g. ``MNIInfant`` cohort 2) can pass through the template-to-template
transforms that TemplateFlow distributes, following PennLINC/qsirecon#425.

Unlike QSIRecon, which only follows transform files in the direction they were written,
a linear file (``.txt``/``.mat``) may also be followed backwards, as
:func:`nipost.load_transforms` inverts it. Nonlinear files (``.h5``) are never inverted.
"""

from __future__ import annotations

import heapq
import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = ['NoTransformChainError', 'find_transform_chain']

LOGGER = logging.getLogger(__name__)

_LINEAR_SUFFIXES = ('.txt', '.mat')
_TRANSFORM_SUFFIXES = ('.h5', *_LINEAR_SUFFIXES)

# BIDS labels are alphanumeric; '+' joins a template and its cohort (MNIInfant+2)
_LABEL = r'[A-Za-z0-9+]+'
_FROM_RE = re.compile(rf'(?:^|_)from-({_LABEL})(?=_)')
_TO_RE = re.compile(rf'(?:^|_)to-({_LABEL})(?=_)')
_MODE_RE = re.compile(rf'(?:^|_)mode-({_LABEL})(?=_)')

# tpl-<TO>[_cohort-<N>]_from-<FROM>[_mode-<MODE>]_xfm.h5
_TF_XFM_RE = re.compile(
    r'tpl-(?P<to>[A-Za-z0-9]+)'
    r'(?:_cohort-(?P<cohort>[A-Za-z0-9]+))?'
    rf'_from-(?P<frm>{_LABEL})'
    r'(?:_mode-(?P<mode>[A-Za-z0-9]+))?'
    r'_xfm\.h5$'
)

# TemplateFlow files that map images opposite to their names. TemplateFlow 2.0 removed
# this one (templateflow/tpl-MNI152NLin6Asym#9), but clients before 27.0 still serve it.
_TF_MISLABELED = frozenset({'tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-image_xfm.h5'})

type _Transforms = str | os.PathLike[str] | Iterable[_Transforms] | Mapping[str, _Transforms]


class NoTransformChainError(ValueError):
    """No chain of transforms links two spaces"""


@dataclass(frozen=True)
class _Link:
    """One transform file, as a directed ``frm -> to`` image link

    The path of a ``'templateflow'`` link may not have been fetched yet.
    """

    path: str
    frm: str
    to: str
    source: Literal['dataset', 'templateflow'] = 'dataset'

    @property
    def invertible(self) -> bool:
        """Whether the file is linear, so it can be followed backwards"""
        return Path(self.path).suffix in _LINEAR_SUFFIXES


@dataclass(frozen=True)
class _Step:
    """One link of a chain, and whether it is followed backwards (inverted)"""

    link: _Link
    inverse: bool = False

    @property
    def end(self) -> str:
        """The space this step resamples into"""
        return self.link.frm if self.inverse else self.link.to


def find_transform_chain(
    src: str,
    dst: str,
    transforms: _Transforms,
) -> tuple[list[Path], list[bool]]:
    """Find the transforms that resample images from space ``src`` into space ``dst``

    The shortest chain through ``transforms`` is used, and TemplateFlow is not
    consulted. If ``transforms`` do not link the two spaces, the template-to-template
    transforms TemplateFlow distributes are added, and the shortest chain is used;
    among chains of equal length, the one with fewer TemplateFlow transforms.
    Only the TemplateFlow transforms on that chain are downloaded.

    Remaining ties go to the chain with fewer inverted transforms, then by space name,
    so the result does not depend on the order of ``transforms``.

    Parameters
    ----------
    src, dst
        The spaces to link, as in BIDS ``from-``/``to-`` entities, e.g., ``'T1w'``
        and ``'MNI152NLin2009cAsym'``. A template cohort is written as
        :func:`nipost.bids.sanitize_space` writes it, e.g., ``'MNIInfant+2'``.
    transforms
        BIDS-named ``from-<X>_to-<Y>_mode-image_xfm`` files, as paths, or nested in
        lists or mappings, such as the ``transforms`` or ``all_transforms`` groups of
        :func:`nipost.bids.collect_derivatives` with the bundled ``anat`` spec.
        Files that are not image-mode ``.h5``, ``.txt`` or ``.mat`` transforms are
        ignored. Linear (``.txt``/``.mat``) transforms may be inverted; ``.h5``
        transforms are not.

    Returns
    -------
    paths, inverse
        Arguments for :func:`nipost.load_transforms`, in the order it takes them.
        Both are empty when ``src == dst``.

    Raises
    ------
    NoTransformChainError
        If no chain links the two spaces.
    ValueError
        If two files of the same source link the same two spaces in the same direction.

    Examples
    --------
    >>> paths, inverse = find_transform_chain(
    ...     'T1w',
    ...     'MNI152NLin2009cAsym',
    ...     ['sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5'],
    ... )
    >>> [path.name for path in paths], inverse
    (['sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5'], [False])
    """
    links = _dataset_links(transforms)
    try:
        steps = _search(links, src, dst)
    except NoTransformChainError:
        links = [*links, *_templateflow_links()]
        steps = _search(links, src, dst)
        spaces = ' -> '.join([src, *(step.end for step in steps)])
        LOGGER.info(
            'No transforms link %s to %s; chaining through %s with TemplateFlow transforms.',
            src,
            dst,
            spaces,
        )

    paths = []
    for step in steps:
        if step.link.source == 'templateflow':
            paths.append(_fetch_templateflow(step.link))
        else:
            paths.append(Path(step.link.path))

    return paths, [step.inverse for step in steps]


def _dataset_links(transforms: _Transforms) -> list[_Link]:
    """Parse the BIDS-named transform files among ``transforms``, sorted by path"""
    links = {}
    for path in _flatten(transforms):
        name = Path(path).name
        if Path(name).suffix not in _TRANSFORM_SUFFIXES or '_xfm.' not in name:
            continue

        frm, to, mode = _FROM_RE.search(name), _TO_RE.search(name), _MODE_RE.search(name)
        if frm is None or to is None or (mode is not None and mode.group(1) != 'image'):
            continue

        links[str(path)] = _Link(path=str(path), frm=frm.group(1), to=to.group(1))

    return [links[path] for path in sorted(links)]


def _flatten(transforms: _Transforms) -> Iterable[str | os.PathLike[str]]:
    """Yield the paths in arbitrarily nested lists and mappings"""
    if isinstance(transforms, str | os.PathLike):
        yield transforms
    elif isinstance(transforms, Mapping):
        for value in transforms.values():
            yield from _flatten(value)
    else:
        for value in transforms:
            yield from _flatten(value)


def _search(links: Iterable[_Link], src: str, dst: str) -> list[_Step]:
    """Return the cheapest chain of steps from ``src`` to ``dst``

    Chains are ranked by the number of steps, then the number of TemplateFlow links,
    then the number of inverted links. Remaining ties go to the chain whose spaces
    sort first.
    """
    # Every way to take one step, keyed by the space it leaves from
    options: dict[str, dict[str, list[_Step]]] = {}
    for link in links:
        options.setdefault(link.frm, {}).setdefault(link.to, []).append(_Step(link))
        if link.invertible:
            options.setdefault(link.to, {}).setdefault(link.frm, []).append(_Step(link, True))

    # Dijkstra over lexicographic costs; the list of spaces breaks ties
    queue: list[tuple[tuple[int, int, int], list[str], list[_Step]]] = [((0, 0, 0), [src], [])]
    settled: set[str] = set()
    while queue:
        total, spaces, steps = heapq.heappop(queue)
        here = spaces[-1]
        if here in settled:
            continue

        settled.add(here)
        if here == dst:
            return steps

        for there, candidates in sorted(options.get(here, {}).items()):
            if there in settled:
                continue

            step = _best_step(here, there, candidates)
            cost = _cost(step)
            new_total = (total[0] + cost[0], total[1] + cost[1], total[2] + cost[2])
            heapq.heappush(queue, (new_total, [*spaces, there], [*steps, step]))

    raise NoTransformChainError(f'No chain of transforms links {src} to {dst}.')


def _cost(step: _Step) -> tuple[int, int, int]:
    return (1, int(step.link.source == 'templateflow'), int(step.inverse))


def _best_step(here: str, there: str, candidates: list[_Step]) -> _Step:
    """Pick the cheapest way to take one step, refusing ambiguous files"""
    ranked = sorted(candidates, key=lambda step: (_cost(step), step.link.path))
    best = ranked[0]
    ties = [step for step in ranked if _cost(step) == _cost(best)]
    if len(ties) > 1:
        paths = '\n\t'.join(step.link.path for step in ties)
        raise ValueError(f'More than one transform links {here} to {there}:\n\t{paths}')

    return best


def _templateflow_links() -> list[_Link]:
    """List TemplateFlow's template-to-template transforms, without downloading them

    Files known to map images opposite to their names are left out.
    """
    from templateflow import api

    links = []
    for template in api.templates():
        for path in api.ls(template, suffix='xfm', extension='.h5'):
            if Path(path).name in _TF_MISLABELED:
                continue

            link = _parse_templateflow(path)
            if link is not None:
                links.append(link)

    return links


def _parse_templateflow(name: str | os.PathLike[str]) -> _Link | None:
    """Parse the name of a TemplateFlow template-to-template transform

    A target with a cohort is named ``<template>+<cohort>``. Returns ``None`` for names
    that are not image-mode ``.h5`` transforms.
    """
    match = _TF_XFM_RE.search(Path(name).name)
    if match is None or match.group('mode') not in (None, 'image'):
        return None

    to = match.group('to')
    if match.group('cohort'):
        to = f'{to}+{match.group("cohort")}'

    return _Link(path=str(name), frm=match.group('frm'), to=to, source='templateflow')


def _fetch_templateflow(link: _Link) -> Path:
    """Download a TemplateFlow transform if needed, and return its local path"""
    from templateflow import api

    template, _, cohort = link.to.partition('+')
    query = {'from': link.frm, 'suffix': 'xfm', 'extension': '.h5'}
    if cohort:
        query['cohort'] = cohort

    if '_mode-' in Path(link.path).name:
        query['mode'] = 'image'

    found = api.get(template, **query)
    if not found or isinstance(found, list | tuple):
        raise FileNotFoundError(
            f'Expected one from-{link.frm} transform for template {link.to} in TemplateFlow, '
            f'but found: {found}'
        )

    return Path(found)
