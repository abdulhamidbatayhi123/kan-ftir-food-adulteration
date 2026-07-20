from paper2.bands_paper2 import assign_band2


def test_lipid_band_still_assigned():
    assert "C=O" in assign_band2(1743)["assignment"]


def test_water_band_assigned_for_juice():
    a = assign_band2(3300)          # broad O-H stretch (water / sugars)
    assert a["assignment"] != "Unassigned"


def test_sugar_co_band_assigned():
    a = assign_band2(1040)          # C-O of sugars (glucose/fructose/sucrose)
    assert a["assignment"] != "Unassigned"


def test_unassigned_region_returns_placeholder():
    assert assign_band2(500)["assignment"] == "Unassigned"
