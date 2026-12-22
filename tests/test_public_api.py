from importlib.metadata import version

import nipost


def test_public_symbols_exposed():
    for name in (
        'correct_slice_timing',
        'resample_image',
        'reconstruct_fieldmap',
        'reconstruct_gradient',
        'load_transforms',
        'get_trt',
        'get_pe_info',
        'ensure_positive_cosines',
    ):
        assert hasattr(nipost, name), name


def test_version_matches_distribution():
    assert nipost.__version__ == version('nipost')
