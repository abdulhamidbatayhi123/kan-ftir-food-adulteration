"""Per-food physical-sample group keys for leakage-free splitting.

Each function maps a raw scan id (the first column of the clean sheet) to the physical-sample id by
stripping the trailing replicate index. Whitespace is removed and case lowered so inconsistent
hand-entered ids (e.g. '4.kahve 0' vs '1.kahve0') normalise. Verified leakage-clean: every resulting
group contains exactly one blend composition (see tests/test_loaders.py)."""
import re


def _norm(s) -> str:
    return re.sub(r"\s+", "", str(s)).strip().lower()


def oil_group_key(sample_id) -> str:
    """Map a raw oil scan id to its physical-sample id. Ids are '<brand><level>_<rep>' with
    brand 1-5 and level 1(=100%)..11(=70%); e.g. '18_1' = brand1/level8/rep1.

    Two data quirks are normalised here (see docs/paper2_data_audit.md):
    - A re-scanned replicate carries a *second* suffix ('18_5_2' = re-scan 2 of '18_5'); we strip
      one OR MORE trailing '_<rep>'/'.<rep>' groups so it collapses to '18', not a spurious '18_5'
      group (which would split one blend across train and test = leakage).
    - The five pure olive oils were also acquired in a separate appended block labelled 'Z<brand>'
      (Z = Zeytinyagi). 'Z<brand>' is the same physical sample as '<brand>1' (pure, level 1); merging
      them yields the 5 pure samples / 20 spectra-per-sample the acquisition protocol reports and
      avoids double-counting the pure oils as ten groups.
    """
    s = _norm(sample_id)
    m = re.fullmatch(r"z(\d+)", s)
    if m:
        return m.group(1) + "1"
    return re.sub(r"([._]\d+)+$", "", s)


def coffee_group_key(sample_id) -> str:
    """'1.kahve0.1' -> '1.kahve0', '4.kahve 0.3' -> '4.kahve0'. Strip trailing '.<rep>'."""
    return re.sub(r"\.\d+$", "", _norm(sample_id))


def juice_group_key(sample_id) -> str:
    """'p1.1' -> 'p1', 'p10.5' -> 'p10', 'p1.1_2' -> 'p1'. Key = 'p' + leading integer."""
    s = _norm(sample_id)
    m = re.match(r"(p\d+)", s)
    return m.group(1) if m else s
