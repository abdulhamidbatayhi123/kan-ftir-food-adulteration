from paper2.detect import choose_threshold
from paper2.loaders import load_coffee


def test_threshold_in_scan_range():
    ds = load_coffee()
    t = choose_threshold(ds, preprocess="snv", seed=0)
    assert 85.0 <= t <= 100.5
