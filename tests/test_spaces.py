from dataclasses import dataclass, field
from pathlib import Path

import pytest

import nipost.spaces
from nipost import NoTransformChainError, find_transform_chain
from nipost.spaces import _Link, _parse_templateflow

# fMRIPrep-shaped transforms
T1W_TO_2009C = 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5'
C2009_TO_T1W = 'sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5'
T1W_TO_6 = 'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'
T1W_TO_FS = 'sub-01_from-T1w_to-fsnative_mode-image_xfm.txt'
BOLD_TO_T1W = 'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'

# TemplateFlow transforms
TF_2009C_TO_6 = 'tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-image_xfm.h5'
TF_6_TO_INFANT = 'tpl-MNIInfant_cohort-2_from-MNI152NLin6Asym_mode-image_xfm.h5'
TF_LINKS = [
    _Link(TF_2009C_TO_6, 'MNI152NLin2009cAsym', 'MNI152NLin6Asym', source='templateflow'),
    _Link(TF_6_TO_INFANT, 'MNI152NLin6Asym', 'MNIInfant+2', source='templateflow'),
]


@dataclass
class TemplateFlowCalls:
    """How often TemplateFlow was listed, and which transforms were fetched"""

    listed: int = 0
    fetched: list[str] = field(default_factory=list)


@pytest.fixture
def templateflow(monkeypatch) -> TemplateFlowCalls:
    """Stand in for TemplateFlow, recording which transforms are fetched"""
    calls = TemplateFlowCalls()

    def links() -> list[_Link]:
        calls.listed += 1
        return TF_LINKS

    def fetch(link: _Link) -> Path:
        calls.fetched.append(link.path)
        return Path('/templateflow') / link.path

    monkeypatch.setattr(nipost.spaces, '_templateflow_links', links)
    monkeypatch.setattr(nipost.spaces, '_fetch_templateflow', fetch)
    return calls


def names(paths):
    return [Path(path).name for path in paths]


def test_same_space_is_empty_chain(templateflow):
    assert find_transform_chain('T1w', 'T1w', [T1W_TO_2009C]) == ([], [])
    assert templateflow.listed == 0


def test_dataset_transform_used_without_templateflow(templateflow):
    paths, inverse = find_transform_chain('T1w', 'MNI152NLin2009cAsym', [T1W_TO_2009C])
    assert (names(paths), inverse) == ([T1W_TO_2009C], [False])
    assert templateflow.listed == 0


def test_chain_through_linear_and_nonlinear(templateflow):
    paths, inverse = find_transform_chain(
        'boldref',
        'MNI152NLin2009cAsym',
        [BOLD_TO_T1W, T1W_TO_2009C],
    )
    assert (names(paths), inverse) == ([BOLD_TO_T1W, T1W_TO_2009C], [False, False])


def test_linear_transform_followed_backwards_is_inverted(templateflow):
    paths, inverse = find_transform_chain(
        'fsnative',
        'MNI152NLin2009cAsym',
        [T1W_TO_FS, T1W_TO_2009C],
    )
    assert (names(paths), inverse) == ([T1W_TO_FS, T1W_TO_2009C], [True, False])


def test_nonlinear_transform_is_never_inverted(templateflow):
    with pytest.raises(NoTransformChainError):
        find_transform_chain('MNI152NLin2009cAsym', 'T1w', [T1W_TO_2009C])

    paths, inverse = find_transform_chain('MNI152NLin2009cAsym', 'T1w', [C2009_TO_T1W])
    assert (names(paths), inverse) == ([C2009_TO_T1W], [False])


def test_chain_through_templateflow(templateflow):
    paths, inverse = find_transform_chain(
        'boldref',
        'MNIInfant+2',
        [BOLD_TO_T1W, T1W_TO_2009C],
    )
    assert names(paths) == [BOLD_TO_T1W, T1W_TO_2009C, TF_2009C_TO_6, TF_6_TO_INFANT]
    assert inverse == [False] * 4
    # Only the TemplateFlow transforms on the chain are fetched
    assert templateflow.fetched == [TF_2009C_TO_6, TF_6_TO_INFANT]
    assert paths[2] == Path('/templateflow') / TF_2009C_TO_6


def test_shortest_chain_through_templateflow(templateflow):
    # T1w -> MNI6 -> MNIInfant+2 is shorter than T1w -> 2009c -> MNI6 -> MNIInfant+2
    paths, _ = find_transform_chain('T1w', 'MNIInfant+2', [T1W_TO_2009C, T1W_TO_6])
    assert names(paths) == [T1W_TO_6, TF_6_TO_INFANT]
    assert templateflow.fetched == [TF_6_TO_INFANT]


def test_dataset_transform_preferred_to_templateflow_for_one_step(templateflow):
    # The dataset and TemplateFlow both link 2009c to MNI6; the dataset's file wins
    c2009_to_6 = 'sub-01_from-MNI152NLin2009cAsym_to-MNI152NLin6Asym_mode-image_xfm.h5'
    paths, _ = find_transform_chain('T1w', 'MNIInfant+2', [T1W_TO_2009C, c2009_to_6])
    assert names(paths) == [T1W_TO_2009C, c2009_to_6, TF_6_TO_INFANT]
    assert templateflow.fetched == [TF_6_TO_INFANT]


def test_longer_dataset_chain_preferred_over_templateflow(templateflow):
    # The dataset links the spaces in two steps, so TemplateFlow is not consulted
    a_to_b = 'sub-01_from-MNI152NLin2009cAsym_to-B_mode-image_xfm.h5'
    b_to_6 = 'sub-01_from-B_to-MNI152NLin6Asym_mode-image_xfm.h5'
    paths, _ = find_transform_chain('MNI152NLin2009cAsym', 'MNI152NLin6Asym', [a_to_b, b_to_6])
    assert names(paths) == [a_to_b, b_to_6]
    assert templateflow.listed == 0


def test_unreachable_space_raises(templateflow):
    with pytest.raises(NoTransformChainError, match='T1w to UNCInfant'):
        find_transform_chain('T1w', 'UNCInfant', [T1W_TO_2009C])

    assert templateflow.listed == 1


def test_ambiguous_transforms_raise(templateflow):
    other = 'sub-01_desc-other_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5'
    with pytest.raises(ValueError, match='More than one transform'):
        find_transform_chain('T1w', 'MNI152NLin2009cAsym', [T1W_TO_2009C, other])


def test_result_independent_of_order(templateflow):
    transforms = [BOLD_TO_T1W, T1W_TO_2009C, T1W_TO_FS, C2009_TO_T1W]
    expected = find_transform_chain('fsnative', 'MNIInfant+2', transforms)
    assert find_transform_chain('fsnative', 'MNIInfant+2', transforms[::-1]) == expected


def test_nested_collect_derivatives_output(templateflow):
    """Takes collect_derivatives groups as they are, and skips non-transforms."""
    anat_transforms = {
        'MNI152NLin2009cAsym': {'forward': T1W_TO_2009C, 'reverse': C2009_TO_T1W},
    }
    all_transforms = {
        'image': [
            T1W_TO_2009C,  # Also in anat_transforms; not ambiguous
            T1W_TO_FS,
            'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.json',
            'sub-01_from-T1w_to-MNI152NLin6Asym_mode-points_xfm.h5',
            'sub-01_desc-preproc_T1w.nii.gz',
        ],
    }
    paths, inverse = find_transform_chain(
        'fsnative',
        'MNI152NLin2009cAsym',
        [anat_transforms, all_transforms],
    )
    assert (names(paths), inverse) == ([T1W_TO_FS, T1W_TO_2009C], [True, False])

    # Neither the sidecar nor the points-mode file links T1w to MNI6 in the dataset
    paths, _ = find_transform_chain('T1w', 'MNI152NLin6Asym', all_transforms)
    assert names(paths) == [T1W_TO_2009C, TF_2009C_TO_6]


@pytest.fixture
def templateflow_api(monkeypatch):
    """A fake TemplateFlow client, recording the queries it gets"""
    api = pytest.importorskip('templateflow.api')
    queries: list[tuple[str, dict]] = []
    listing = {
        'MNI152NLin6Asym': [
            f'/tf/tpl-MNI152NLin6Asym/{TF_2009C_TO_6}',
            '/tf/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-points_xfm.h5',
            '/tf/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_from-MNIInfant+1_mode-image_xfm.h5',
        ],
        'MNIInfant': [f'/tf/tpl-MNIInfant/cohort-2/{TF_6_TO_INFANT}'],
        'fsLR': [],
    }

    def get(template, **query):
        queries.append((template, query))
        return Path('/tf') / f'tpl-{template}' / 'found_xfm.h5'

    monkeypatch.setattr(api, 'templates', lambda: list(listing))
    monkeypatch.setattr(api, 'ls', lambda template, **query: listing[template])
    monkeypatch.setattr(api, 'get', get)
    return queries


def test_templateflow_links_lists_image_transforms(templateflow_api):
    links = nipost.spaces._templateflow_links()
    assert [(link.frm, link.to, link.source) for link in links] == [
        ('MNIInfant+1', 'MNI152NLin6Asym', 'templateflow'),
        ('MNI152NLin6Asym', 'MNIInfant+2', 'templateflow'),
    ]
    # Listing downloads nothing
    assert templateflow_api == []


def test_mislabeled_templateflow_transform_is_not_used(templateflow_api):
    # The file named 2009c -> MNI6 maps MNI6 -> 2009c (templateflow/tpl-MNI152NLin6Asym#9)
    with pytest.raises(NoTransformChainError, match='links T1w to MNI152NLin6Asym'):
        find_transform_chain('T1w', 'MNI152NLin6Asym', [T1W_TO_2009C])

    assert templateflow_api == []


def test_fetch_templateflow_queries(templateflow_api):
    infant = nipost.spaces._fetch_templateflow(TF_LINKS[1])
    assert infant == Path('/tf/tpl-MNIInfant/found_xfm.h5')

    no_mode = _Link(
        'tpl-MNI152NLin6Asym_from-MNIInfant+2_xfm.h5', 'MNIInfant+2', 'MNI152NLin6Asym'
    )
    nipost.spaces._fetch_templateflow(no_mode)

    assert templateflow_api == [
        (
            'MNIInfant',
            {
                'from': 'MNI152NLin6Asym',
                'suffix': 'xfm',
                'extension': '.h5',
                'cohort': '2',
                'mode': 'image',
            },
        ),
        ('MNI152NLin6Asym', {'from': 'MNIInfant+2', 'suffix': 'xfm', 'extension': '.h5'}),
    ]


@pytest.mark.parametrize('found', [[], ['/tf/a_xfm.h5', '/tf/b_xfm.h5']])
def test_fetch_templateflow_requires_one_file(monkeypatch, found):
    api = pytest.importorskip('templateflow.api')
    monkeypatch.setattr(api, 'get', lambda template, **query: found)
    with pytest.raises(FileNotFoundError, match='Expected one from-MNI152NLin2009cAsym'):
        nipost.spaces._fetch_templateflow(TF_LINKS[0])


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        (
            'tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-image_xfm.h5',
            ('MNI152NLin2009cAsym', 'MNI152NLin6Asym'),
        ),
        (
            'tpl-MNIInfant_cohort-2_from-MNI152NLin6Asym_mode-image_xfm.h5',
            ('MNI152NLin6Asym', 'MNIInfant+2'),
        ),
        ('tpl-MNI152NLin6Asym_from-MNIInfant+2_xfm.h5', ('MNIInfant+2', 'MNI152NLin6Asym')),
        ('tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-points_xfm.h5', None),
        ('tpl-MNI152NLin6Asym_res-01_T1w.nii.gz', None),
    ],
)
def test_parse_templateflow(name, expected):
    link = _parse_templateflow(name)
    if expected is None:
        assert link is None
    else:
        assert link is not None
        assert (link.frm, link.to, link.source) == (*expected, 'templateflow')
