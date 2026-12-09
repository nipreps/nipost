import pytest

from nipost.spaces import (
    NoTransformChainError,
    Step,
    Xfm,
    chain_spaces,
    find_transform_chain,
    parse_templateflow_xfm,
)

# fMRIPrep-shaped dataset transforms
T1W_TO_2009C = Xfm(
    'from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5', 'T1w', 'MNI152NLin2009cAsym'
)
C2009_TO_T1W = Xfm(
    'from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5', 'MNI152NLin2009cAsym', 'T1w'
)
BOLD_TO_T1W = Xfm('from-boldref_to-T1w_mode-image_xfm.txt', 'boldref', 'T1w')

# TemplateFlow transforms
TF_2009C_TO_6 = Xfm(
    'tpl-MNI152NLin6Asym_from-MNI152NLin2009cAsym_mode-image_xfm.h5',
    'MNI152NLin2009cAsym',
    'MNI152NLin6Asym',
    source='templateflow',
)
TF_6_TO_INFANT = Xfm(
    'tpl-MNIInfant_cohort-2_from-MNI152NLin6Asym_mode-image_xfm.h5',
    'MNI152NLin6Asym',
    'MNIInfant+2',
    source='templateflow',
)


def test_same_space_is_empty_chain():
    assert find_transform_chain([T1W_TO_2009C], 'T1w', 'T1w') == []


def test_dataset_chain_through_linear_and_nonlinear():
    steps = find_transform_chain([BOLD_TO_T1W, T1W_TO_2009C], 'boldref', 'MNI152NLin2009cAsym')
    assert steps == [Step(BOLD_TO_T1W), Step(T1W_TO_2009C)]


def test_linear_edge_walked_backwards_is_inverted():
    steps = find_transform_chain([BOLD_TO_T1W, C2009_TO_T1W], 'MNI152NLin2009cAsym', 'boldref')
    assert steps == [Step(C2009_TO_T1W), Step(BOLD_TO_T1W, inverse=True)]


def test_nonlinear_edge_is_never_inverted():
    with pytest.raises(NoTransformChainError):
        find_transform_chain([T1W_TO_2009C], 'MNI152NLin2009cAsym', 'T1w')


def test_chain_through_templateflow_templates():
    edges = [BOLD_TO_T1W, T1W_TO_2009C, TF_2009C_TO_6, TF_6_TO_INFANT]
    steps = find_transform_chain(edges, 'boldref', 'MNIInfant+2')
    assert [step.xfm for step in steps] == [
        BOLD_TO_T1W,
        T1W_TO_2009C,
        TF_2009C_TO_6,
        TF_6_TO_INFANT,
    ]
    assert chain_spaces('boldref', steps) == [
        'boldref',
        'T1w',
        'MNI152NLin2009cAsym',
        'MNI152NLin6Asym',
        'MNIInfant+2',
    ]


def test_dataset_transform_preferred_over_templateflow():
    direct = Xfm('from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5', 'T1w', 'MNI152NLin6Asym')
    tf_same_hop = Xfm(
        'tpl-MNI152NLin6Asym_from-T1w_xfm.h5', 'T1w', 'MNI152NLin6Asym', source='templateflow'
    )
    steps = find_transform_chain([tf_same_hop, direct], 'T1w', 'MNI152NLin6Asym')
    assert steps == [Step(direct)]


def test_shorter_chain_beats_dataset_preference():
    # Two dataset hops vs. one TemplateFlow hop: hop count is ranked first
    a_to_b = Xfm('from-A_to-B_mode-image_xfm.h5', 'A', 'B')
    b_to_c = Xfm('from-B_to-C_mode-image_xfm.h5', 'B', 'C')
    tf_a_to_c = Xfm('tpl-C_from-A_xfm.h5', 'A', 'C', source='templateflow')
    assert find_transform_chain([a_to_b, b_to_c, tf_a_to_c], 'A', 'C') == [Step(tf_a_to_c)]


def test_ambiguous_hop_raises():
    dup = Xfm(
        'from-T1w_to-MNI152NLin2009cAsym_desc-other_mode-image_xfm.h5',
        'T1w',
        'MNI152NLin2009cAsym',
    )
    with pytest.raises(ValueError, match='More than one transform'):
        find_transform_chain([T1W_TO_2009C, dup], 'T1w', 'MNI152NLin2009cAsym')


def test_result_independent_of_edge_order():
    edges = [BOLD_TO_T1W, T1W_TO_2009C, TF_2009C_TO_6, TF_6_TO_INFANT]
    expected = find_transform_chain(edges, 'boldref', 'MNIInfant+2')
    assert find_transform_chain(edges[::-1], 'boldref', 'MNIInfant+2') == expected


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
def test_parse_templateflow_xfm(name, expected):
    xfm = parse_templateflow_xfm(name)
    if expected is None:
        assert xfm is None
    else:
        assert (xfm.frm, xfm.to, xfm.source) == (*expected, 'templateflow')
