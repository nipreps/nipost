from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip('bids')
pytest.importorskip('niworkflows')

import nipost.bids._layout
from nipost.bids.collect import collect_transform_edges
from nipost.spaces import Step, find_transform_chain


@pytest.fixture(scope='module', autouse=True)
def disable_layout_cache():
    with mock.patch('nipost.bids.collect.get_layout', nipost.bids._layout.get_layout.__wrapped__):
        yield


def _write(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # PyBIDS parses JSON sidecars, so they must be valid JSON
    path.write_text('{}' if path.suffix == '.json' else '')


def test_collect_transform_edges(tmp_path, deriv_dataset):
    root = deriv_dataset(tmp_path / 'deriv')
    anat = root / 'sub-01' / 'anat'
    func = root / 'sub-01' / 'func'
    _write(anat / 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5')
    _write(anat / 'sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5')
    _write(anat / 'sub-01_from-T1w_to-fsnative_mode-image_xfm.txt')
    _write(func / 'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt')
    # Sidecars, not image-mode, and another subject: none is an edge
    _write(anat / 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.json')
    _write(anat / 'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.json')
    _write(anat / 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-points_xfm.h5')
    _write(root / 'sub-02' / 'anat' / 'sub-02_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5')

    edges = collect_transform_edges(root, entities={'subject': '01'})
    assert {(xfm.frm, xfm.to) for xfm in edges} == {
        ('T1w', 'MNI152NLin2009cAsym'),
        ('MNI152NLin2009cAsym', 'T1w'),
        ('T1w', 'fsnative'),
        ('boldref', 'T1w'),
    }
    assert all(xfm.source == 'dataset' for xfm in edges)

    steps = find_transform_chain(edges, 'fsnative', 'MNI152NLin2009cAsym')
    assert [(step.xfm.frm, step.xfm.to, step.inverse) for step in steps] == [
        ('T1w', 'fsnative', True),
        ('T1w', 'MNI152NLin2009cAsym', False),
    ]
    assert isinstance(steps[0], Step)
