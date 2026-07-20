import importlib


def test_package_imports():
    assert importlib.import_module("paper2") is not None


def test_data_files_present():
    from kanfood._paths import data_path
    d = data_path("KAN2_DIR", "data", "kan2")
    for fn in ["zeytinyağı tağşiş.xlsx", "Kahve_Tağşiş.xlsx", "meyve suyu tağşiş.xlsx"]:
        assert (d / fn).exists(), f"missing {fn} in {d}"
