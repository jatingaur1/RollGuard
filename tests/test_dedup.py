"""Tests for rollguard.deduplication_engine — MapReduce-style dedup."""
import pandas as pd
from rollguard.deduplication_engine import compare_pair, get_blocking_key


def test_identical_records_high_score():
    """Two identical voter records should score >= 0.95."""
    r1 = {"name": "Amit Kumar", "relative_name": "Ramesh Kumar",
           "age": 35, "gender": "M", "house_no": "10/A", "address": "Street 1"}
    r2 = {"name": "Amit Kumar", "relative_name": "Ramesh Kumar",
           "age": 35, "gender": "M", "house_no": "10/A", "address": "Street 1"}
    score = compare_pair(r1, r2)
    assert score >= 0.95, f"Identical records scored {score}, expected >= 0.95"


def test_different_records_low_score():
    """Completely different records should score < 0.5."""
    r1 = {"name": "Amit Kumar", "relative_name": "Ramesh Kumar",
           "age": 35, "gender": "M", "house_no": "10/A", "address": "Street 1"}
    r2 = {"name": "Sita Devi", "relative_name": "Ram Lal",
           "age": 60, "gender": "F", "house_no": "99/Z", "address": "Street 99"}
    score = compare_pair(r1, r2)
    assert score < 0.5, f"Different records scored {score}, expected < 0.5"


def test_similar_records_moderate_score():
    """Records with similar name but different age should have mid-range score."""
    r1 = {"name": "Amit Kumar", "relative_name": "Ramesh Kumar",
           "age": 35, "gender": "M", "house_no": "10/A", "address": "Street 1"}
    r2 = {"name": "Amit Kr.", "relative_name": "Ramesh Kr.",
           "age": 37, "gender": "M", "house_no": "10/A", "address": "Street 1"}
    score = compare_pair(r1, r2)
    assert 0.5 <= score, f"Similar records scored {score}, expected >= 0.5"


def test_blocking_key_generation():
    """Blocking keys should be non-empty and include phonetic+ageband+gender."""
    r = {"name": "Amit Kumar", "age": 35, "gender": "M",
         "house_no": "10", "address": "Street 1"}
    key = get_blocking_key(r)
    assert key, "Blocking key should be non-empty"
    assert "_M_" in key, f"Blocking key '{key}' should contain gender 'M'"
    assert key.endswith("_7") or "_7" in key, "Should contain age band 7 (35 // 5)"


def test_blocking_key_same_for_similar_names():
    """Similar-sounding names in same age band should get same blocking key."""
    r1 = {"name": "Suresh Kumar", "age": 35, "gender": "M",
          "house_no": "10", "address": "Street 1"}
    r2 = {"name": "Sooresh Kumar", "age": 36, "gender": "M",
          "house_no": "10", "address": "Street 1"}
    key1 = get_blocking_key(r1)
    key2 = get_blocking_key(r2)
    assert key1 == key2, f"Similar names should have same blocking key: '{key1}' vs '{key2}'"


def test_get_split_families_with_exclude_ids():
    """get_split_families should exclude specified IDs and use 3-tuple booth key."""
    from rollguard.booth_rebalancer import get_split_families
    df = pd.DataFrame([
        {"voter_id": "V1", "family_id": 1, "state_id": 1, "ac_id": 1, "booth_id": 10},
        {"voter_id": "V2", "family_id": 1, "state_id": 1, "ac_id": 1, "booth_id": 20},
        {"voter_id": "V3", "family_id": 2, "state_id": 1, "ac_id": 1, "booth_id": 10},
        {"voter_id": "V4", "family_id": 2, "state_id": 1, "ac_id": 1, "booth_id": 10},
    ])
    # Without exclusion, family 1 spans booth 10 & 20 -> split
    split1 = get_split_families(df)
    assert set(split1["voter_id"]) == {"V1", "V2"}

    # With V2 excluded, family 1 only has V1 -> not split
    split2 = get_split_families(df, exclude_ids={"V2"})
    assert split2.empty


def test_get_blocking_keys_p1_p2():
    """get_blocking_keys should return multi-pass P1 and P2 keys."""
    from rollguard.deduplication_engine import get_blocking_keys
    r = {"name": "Amit Kumar", "relative_name": "Ramesh Kumar", "age": 35, "gender": "M"}
    keys = get_blocking_keys(r)
    assert any(k.startswith("P1_") for k in keys), "Should contain Pass 1 (P1_) key"
    assert any(k.startswith("P2_") for k in keys), "Should contain Pass 2 (P2_) key"


def test_evaluate_dedup_toy_case():
    """evaluate_dedup should accurately compute TP, FP, FN, precision, recall, and F1."""
    from rollguard.evaluator import evaluate_dedup
    gt_df = pd.DataFrame([
        {"original_voter_id": "V1", "duplicate_voter_id": "V2"},
        {"original_voter_id": "V3", "duplicate_voter_id": "V4"}
    ])
    dedup_results = [
        {"voter_id_1": "V1", "voter_id_2": "V2", "score": 0.9, "classification": "definite"},
        {"voter_id_1": "V5", "voter_id_2": "V6", "score": 0.88, "classification": "definite"},
    ]
    metrics = evaluate_dedup(dedup_results, gt_df)
    def_m = metrics["Definite"]
    assert def_m["TP"] == 1
    assert def_m["FP"] == 1
    assert def_m["FN"] == 1
    assert def_m["Precision"] == 0.5
    assert def_m["Recall"] == 0.5
    assert round(def_m["F1"], 4) == 0.5


def test_rebalancing_reduces_overloaded_booth():
    """An overloaded booth's voter count should be reduced to at or below capacity."""
    from rollguard.booth_rebalancer import recommend_rebalancing
    records = []
    # Booth 1: 15 voters across 5 families of size 3 (capacity 10)
    for f in range(5):
        for m in range(3):
            records.append({
                "voter_id": f"V_1_{f}_{m}",
                "family_id": f"FAM_{f}",
                "state_id": 1, "ac_id": 1, "booth_id": 1
            })
    # Booth 2: 2 voters (capacity 10)
    records.append({"voter_id": "V_2_0_0", "family_id": "FAM_B2", "state_id": 1, "ac_id": 1, "booth_id": 2})
    records.append({"voter_id": "V_2_0_1", "family_id": "FAM_B2", "state_id": 1, "ac_id": 1, "booth_id": 2})

    df = pd.DataFrame(records)
    moves_df, counts_df = recommend_rebalancing(df, capacity=10)

    b1_counts = counts_df[counts_df["booth_id"] == 1].iloc[0]
    assert b1_counts["before_count"] == 15
    assert b1_counts["after_count"] <= 10
    assert len(moves_df) > 0
    assert all(moves_df["from_booth"] == 1)


def test_rebalancing_no_booth_exceeds_capacity_when_space_exists():
    """No booth should exceed capacity after moves when aggregate capacity exists."""
    from rollguard.booth_rebalancer import recommend_rebalancing
    records = []
    # AC 1 with 3 booths, capacity 10 each (total capacity 30)
    for f in range(6):
        for m in range(3):
            records.append({
                "voter_id": f"V_1_{f}_{m}",
                "family_id": f"FAM_{f}",
                "state_id": 1, "ac_id": 1, "booth_id": 1
            })
    for m in range(4):
        records.append({"voter_id": f"V_2_{m}", "family_id": f"FAM_B2_{m}", "state_id": 1, "ac_id": 1, "booth_id": 2})
    for m in range(2):
        records.append({"voter_id": f"V_3_{m}", "family_id": f"FAM_B3_{m}", "state_id": 1, "ac_id": 1, "booth_id": 3})

    df = pd.DataFrame(records)
    moves_df, counts_df = recommend_rebalancing(df, capacity=10)

    assert not moves_df.empty
    assert (counts_df["after_count"] <= 10).all(), f"Found booths exceeding capacity: {counts_df}"


def test_rebalancing_strategies_least_disruption_vs_fewest_moves():
    """fewest_moves picks largest households first and moves fewer households than least_disruption."""
    from rollguard.booth_rebalancer import recommend_rebalancing
    records = []
    # Booth 1 has 4 single-person households + 1 four-person household = 8 voters (capacity 4)
    for f in range(4):
        records.append({"voter_id": f"V_s_{f}", "family_id": f"FAM_S_{f}", "state_id": 1, "ac_id": 1, "booth_id": 1})
    for m in range(4):
        records.append({"voter_id": f"V_l_{m}", "family_id": "FAM_LARGE", "state_id": 1, "ac_id": 1, "booth_id": 1})
    # Booth 2 is empty-ish (1 voter, capacity 6 so max 5 can fit; let's set capacity=5 and Booth 2=0, wait Booth 2 must exist in df -> 1 voter)
    records.append({"voter_id": "V_b2_0", "family_id": "FAM_B2", "state_id": 1, "ac_id": 1, "booth_id": 2})

    df = pd.DataFrame(records)
    m_least, c_least = recommend_rebalancing(df, capacity=5, strategy="least_disruption")
    m_fewest, c_fewest = recommend_rebalancing(df, capacity=5, strategy="fewest_moves")

    assert len(m_least) == 3  # moves three 1-person households (8 -> 5)
    assert len(m_fewest) == 1  # moves one 4-person household (8 -> 4)
    assert m_fewest.iloc[0]["family_id"] == "FAM_LARGE"
    assert (c_least["after_count"] <= 5).all()
    assert (c_fewest["after_count"] <= 5).all()


def test_explain_pair_matches_compare_pair():
    """explain_pair totals and weighted sums should match compare_pair on 5 sample pairs."""
    from rollguard.deduplication_engine import explain_pair
    sample_pairs = [
        (
            {"name": "Amit Kumar", "relative_name": "Ramesh Kumar", "relation_type": "F", "age": 35, "gender": "M", "house_no": "10/A", "address": "Street 1"},
            {"name": "Amit Kumar", "relative_name": "Ramesh Kumar", "relation_type": "F", "age": 35, "gender": "M", "house_no": "10/A", "address": "Street 1"},
        ),
        (
            {"name": "Amit Kumar", "relative_name": "Ramesh Kumar", "relation_type": "F", "age": 35, "gender": "M", "house_no": "10/A", "address": "Street 1"},
            {"name": "Amit Kr.", "relative_name": "Ramesh Kr.", "relation_type": "F", "age": 37, "gender": "M", "house_no": "10/A", "address": "Street 1"},
        ),
        (
            {"name": "R. Sharma", "relative_name": "Suresh Sharma", "relation_type": "F", "age": 42, "gender": "M", "house_no": "22", "address": "Main Rd"},
            {"name": "Rajesh Sharma", "relative_name": "Suresh Sharma", "relation_type": "F", "age": 41, "gender": "M", "house_no": "22B", "address": "Main Road"},
        ),
        (
            {"name": "Sita Devi", "relative_name": "Ram Lal", "relation_type": "H", "age": 50, "gender": "F", "house_no": "1", "address": "Area 2"},
            {"name": "Sita Devi", "relative_name": "Ram Lal", "relation_type": "H", "age": 50, "gender": "M", "house_no": "1", "address": "Area 2"},
        ),
        (
            {"name": "Priya Singh", "relative_name": "Raj Singh", "relation_type": "F", "age": 28, "gender": "F", "house_no": "40/D", "address": "Street 4"},
            {"name": "Priya Singh", "relative_name": "Raj Singh", "relation_type": "F", "age": 35, "gender": "F", "house_no": "40/D", "address": "Street 4"},
        ),
    ]
    for r1, r2 in sample_pairs:
        exp = explain_pair(r1, r2)
        total = compare_pair(r1, r2)
        assert set(exp.keys()) == {"name", "relative", "age", "address", "total"}
        assert exp["total"] == total
        expected_weighted = 0.40 * exp["name"] + 0.30 * exp["relative"] + 0.15 * exp["age"] + 0.15 * exp["address"]
        assert abs(exp["total"] - expected_weighted) < 1e-12
