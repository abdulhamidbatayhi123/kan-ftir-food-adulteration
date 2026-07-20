import numpy as np
import pytest
from paper2.loaders import load_oil, load_coffee, load_juice
from paper2.parsers import oil_group_key

CASES = {
    # (loader, n_scans, n_groups, target-range). Oil = 55 physical samples (5 brands x 11 levels)
    # after merging the appended pure-oil 'Z' block and the '18_5_2' re-scan (see data audit).
    "oil":    (load_oil,    352, 55, (70, 100)),
    "coffee": (load_coffee, 405, 55, (50, 100)),
    "juice":  (load_juice,  413, 55, (50, 100)),
}


@pytest.mark.parametrize("key", list(CASES))
def test_loader_shapes_groups_targets(key):
    loader, n_scans, n_groups, (lo, hi) = CASES[key]
    ds = loader()
    assert ds.X.shape == (n_scans, 1762)
    assert ds.y.shape == (n_scans, 1)
    assert len(np.unique(ds.groups)) == n_groups
    # axis ascending, full mid-IR range
    assert np.all(np.diff(ds.wavenumbers) > 0)
    assert ds.wavenumbers.min() < 605 and ds.wavenumbers.max() > 3990
    # authentic-fraction target within the documented range
    assert ds.y.min() >= lo - 1e-6 and ds.y.max() <= hi + 1e-6
    # no NaNs in spectra or target
    assert not np.isnan(ds.X).any() and not np.isnan(ds.y).any()


@pytest.mark.parametrize("key", list(CASES))
def test_detection_flag_derived_from_composition(key):
    loader = CASES[key][0]
    ds = loader()
    assert set(np.unique(ds.tagsis)).issubset({0, 1})
    assert np.array_equal(ds.tagsis, (ds.y[:, 0] < 100).astype(int))
    assert 0 < ds.tagsis.mean() < 1          # both classes present


@pytest.mark.parametrize("key", list(CASES))
def test_groups_are_leakage_clean(key):
    """Every physical-sample group must contain exactly one blend composition."""
    loader = CASES[key][0]
    ds = loader()
    for g in np.unique(ds.groups):
        assert len(np.unique(ds.y[ds.groups == g, 0])) == 1, f"group {g} mixes compositions"


def test_oil_double_suffix_rescan_not_split():
    """The re-scanned replicate '18_5_2' must collapse to the same group as '18' (leakage guard)."""
    assert oil_group_key("18_5_2") == oil_group_key("18_1") == "18"


def test_oil_pure_block_merged():
    """The appended pure-oil 'Z<brand>' block maps onto the '<brand>1' pure groups, not new ones."""
    assert oil_group_key("Z1") == oil_group_key("11_1") == "11"
    assert oil_group_key("Z5") == "51"


def test_oil_design_is_balanced_5x11():
    """Oil = 5 brands x 11 levels; every level has exactly five physical samples after cleaning."""
    ds = load_oil()
    levels = np.unique(ds.y[:, 0])
    assert len(levels) == 11
    for lv in levels:
        assert len(np.unique(ds.groups[ds.y[:, 0] == lv])) == 5, f"level {lv} != 5 samples"


def test_juice_p59_relabelled_and_balanced():
    """p59's composition slip is corrected to 55 %, restoring five brands at both 55 % and 65 %."""
    ds = load_juice()
    assert set(np.unique(ds.y[ds.groups == "p59", 0])) == {55.0}
    for lv in (55.0, 65.0):
        assert len(np.unique(ds.groups[ds.y[:, 0] == lv])) == 5, f"level {lv} != 5 samples"
