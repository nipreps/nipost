"""Find chains of transforms between named spaces

A BIDS transform named ``from-<X>_to-<Y>_mode-image`` resamples an image in space X
onto a grid in space Y. TemplateFlow names the same thing ``tpl-<Y>_from-<X>``.
Both are indexed here as a directed edge ``X -> Y``.

A chain from a derivatives dataset's own spaces (e.g. ``T1w``) to a space it was not
normalized to (e.g. ``MNI152NLin6Asym``) can pass through the template-to-template
transforms that TemplateFlow distributes, following PennLINC/qsirecon#425.

Unlike QSIRecon, which only walks transform files in the direction they were written,
an edge whose file is linear (``.txt``/``.mat``) may also be walked backwards, as
:func:`nipost.load_transforms` inverts it. Nonlinear files (``.h5``) are never inverted.

Enumerating TemplateFlow's transforms reads its manifest and downloads nothing.
Only the transforms on a chosen chain are fetched.
"""

from __future__ import annotations

import heapq
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Source = Literal['dataset', 'templateflow']

_LINEAR_SUFFIXES = ('.txt', '.mat')

# tpl-<TO>[_cohort-<N>]_from-<FROM>[_mode-<MODE>]_xfm.h5
_TF_XFM_RE = re.compile(
    r'tpl-(?P<to>[A-Za-z0-9]+)'
    r'(?:_cohort-(?P<cohort>[A-Za-z0-9]+))?'
    r'_from-(?P<frm>[A-Za-z0-9+]+)'
    r'(?:_mode-(?P<mode>[A-Za-z0-9]+))?'
    r'_xfm\.h5$'
)


class NoTransformChainError(ValueError):
    """No chain of transforms links two spaces"""


@dataclass(frozen=True)
class Xfm:
    """One transform file, as a directed ``frm -> to`` image edge

    ``source`` is ``'dataset'`` for a file in a derivatives dataset and
    ``'templateflow'`` for one TemplateFlow distributes, whose ``path`` may not
    have been fetched yet.
    """

    path: str
    frm: str
    to: str
    source: Source = 'dataset'

    @property
    def invertible(self) -> bool:
        """Whether the file is linear, so it can be walked backwards"""
        return Path(self.path).suffix in _LINEAR_SUFFIXES


@dataclass(frozen=True)
class Step:
    """One transform on a chain, and whether it is applied inverted"""

    xfm: Xfm
    inverse: bool = False


def find_transform_chain(edges: Iterable[Xfm], src: str, dst: str) -> list[Step]:
    """Return the shortest chain of transforms resampling images from ``src`` to ``dst``

    Chains are ranked by the number of transforms, then the number of TemplateFlow
    transforms, then the number of inverted transforms, so a dataset's own
    transforms are preferred to TemplateFlow's, and files are preferred in the
    direction they were written. Remaining ties are broken by space name, so the
    result does not depend on the order of ``edges``.

    Parameters
    ----------
    edges
        The available transforms.
    src, dst
        The spaces to link.

    Returns
    -------
    list of Step
        The transforms on the chain, from ``src`` to ``dst``, in the order
        :func:`nipost.load_transforms` takes them. Empty when ``src == dst``.

    Raises
    ------
    NoTransformChainError
        If no chain exists.
    ValueError
        If two files from the same source and in the same direction link one pair
        of spaces.
    """
    # Every way to take one hop, keyed by the space it leaves from
    hops: dict[str, dict[str, list[Step]]] = {}
    for xfm in edges:
        hops.setdefault(xfm.frm, {}).setdefault(xfm.to, []).append(Step(xfm))
        if xfm.invertible:
            hops.setdefault(xfm.to, {}).setdefault(xfm.frm, []).append(Step(xfm, inverse=True))

    def cost(step: Step) -> tuple[int, int, int]:
        return (1, int(step.xfm.source == 'templateflow'), int(step.inverse))

    # Dijkstra over lexicographic costs; the path of space names breaks ties
    queue: list[tuple[tuple[int, int, int], list[str], list[Step]]] = [((0, 0, 0), [src], [])]
    settled: set[str] = set()
    while queue:
        total, spaces, steps = heapq.heappop(queue)
        here = spaces[-1]
        if here in settled:
            continue

        settled.add(here)
        if here == dst:
            return steps

        for there, options in sorted(hops.get(here, {}).items()):
            if there in settled:
                continue

            best = _best_step(here, there, options, cost)
            step_cost = cost(best)
            new_total = (
                total[0] + step_cost[0],
                total[1] + step_cost[1],
                total[2] + step_cost[2],
            )
            heapq.heappush(queue, (new_total, [*spaces, there], [*steps, best]))

    raise NoTransformChainError(f'No chain of transforms links {src} to {dst}.')


def _best_step(here, there, options, cost) -> Step:
    """Pick the cheapest way to take one hop, refusing ambiguous files"""
    ranked = sorted(options, key=lambda step: (cost(step), step.xfm.path))
    best = ranked[0]
    ties = [step for step in ranked if cost(step) == cost(best)]
    if len(ties) > 1:
        paths = '\n\t'.join(step.xfm.path for step in ties)
        raise ValueError(f'More than one transform links {here} to {there}:\n\t{paths}')

    return best


def chain_spaces(src: str, steps: list[Step]) -> list[str]:
    """Return the spaces a chain passes through, from ``src`` to its end"""
    spaces = [src]
    for step in steps:
        spaces.append(step.xfm.frm if step.inverse else step.xfm.to)

    return spaces


def templateflow_edges() -> list[Xfm]:
    """List TemplateFlow's template-to-template transforms, without downloading them"""
    from templateflow import api

    edges = []
    for template in api.templates():
        for path in api.ls(template, suffix='xfm', extension='.h5'):
            xfm = parse_templateflow_xfm(path)
            if xfm is not None:
                edges.append(xfm)

    return edges


def parse_templateflow_xfm(name: str | Path) -> Xfm | None:
    """Parse the name of a TemplateFlow template-to-template transform

    A target with a cohort is named ``<template>+<cohort>``, as in
    :func:`nipost.bids.sanitize_space`. Returns ``None`` for names that are not
    image-mode ``.h5`` transforms.
    """
    match = _TF_XFM_RE.search(Path(name).name)
    if match is None or match.group('mode') not in (None, 'image'):
        return None

    to = match.group('to')
    if match.group('cohort'):
        to = f'{to}+{match.group("cohort")}'

    return Xfm(path=str(name), frm=match.group('frm'), to=to, source='templateflow')


def fetch_chain(steps: list[Step]) -> tuple[list[Path], list[bool]]:
    """Fetch any TemplateFlow transforms on a chain

    Returns
    -------
    paths, inverse
        Arguments for :func:`nipost.load_transforms`.
    """
    paths = []
    for step in steps:
        if step.xfm.source == 'templateflow':
            paths.append(_fetch_templateflow_xfm(step.xfm))
        else:
            paths.append(Path(step.xfm.path))

    return paths, [step.inverse for step in steps]


def _fetch_templateflow_xfm(xfm: Xfm) -> Path:
    """Download a TemplateFlow transform if needed, and return its local path"""
    from templateflow import api

    template, _, cohort = xfm.to.partition('+')
    query = {'from': xfm.frm, 'suffix': 'xfm', 'extension': '.h5'}
    if cohort:
        query['cohort'] = cohort

    if '_mode-' in Path(xfm.path).name:
        query['mode'] = 'image'

    found = api.get(template, **query)
    if not found or isinstance(found, list | tuple):
        raise FileNotFoundError(
            f'Expected one from-{xfm.frm} transform for template {xfm.to} in TemplateFlow, '
            f'but found: {found}'
        )

    return Path(found)
