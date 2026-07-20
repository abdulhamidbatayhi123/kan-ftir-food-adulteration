from paper2.parsers import oil_group_key, coffee_group_key, juice_group_key


def test_oil_keys_strip_replicate():
    assert oil_group_key("11_1") == "11"
    assert oil_group_key("11_17") == "11"
    assert oil_group_key("Z3") == "31"           # appended pure-oil block: Z<brand> == <brand>1
    assert oil_group_key("18_5_2") == "18"        # re-scanned replicate: strip both suffixes
    assert oil_group_key("110_2") == "110"


def test_coffee_keys_strip_replicate_and_space():
    assert coffee_group_key("1.kahve0.1") == "1.kahve0"
    assert coffee_group_key("1.kahve0.10") == "1.kahve0"
    assert coffee_group_key("4.kahve 0.3") == "4.kahve0"   # internal space normalised
    assert coffee_group_key("2.kahve3") == "2.kahve3"      # already a sample-level name


def test_juice_keys_collapse_to_p_number():
    assert juice_group_key("p30") == "p30"
    assert juice_group_key("p1.1") == "p1"
    assert juice_group_key("p10.5") == "p10"
    assert juice_group_key("p1.1_2") == "p1"
