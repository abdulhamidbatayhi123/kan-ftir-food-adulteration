from paper2.preprocess_select import choose_preprocess, CANDIDATES
from paper2.loaders import load_coffee, load_juice


def test_returns_valid_candidate():
    p, r2 = choose_preprocess(load_coffee(), seed=0)
    assert p in CANDIDATES
    assert -5.0 <= r2 <= 1.0


def test_aqueous_juice_prefers_a_derivative():
    """SNV alone breaks the water-baselined juice; a Savitzky-Golay derivative must be chosen."""
    p, r2 = choose_preprocess(load_juice(), seed=0)
    assert "sg" in p
