"""Tests for rollguard.bm25_ranker — Okapi BM25 ranking engine."""
import pandas as pd
from rollguard.inverted_index import build_index
from rollguard.bm25_ranker import rank, substring_search_baseline


def _make_test_df():
    """Small test DataFrame with known voters."""
    return pd.DataFrame([
        {"voter_id": "V1", "name": "Rahul Sharma", "relative_name": "Ramesh Sharma",
         "epic_no": "EPC0000001", "house_no": "10/A", "age": 30, "gender": "M",
         "address": "Street 1", "family_id": "F1", "state_id": 1, "ac_id": 1, "booth_id": 1},
        {"voter_id": "V2", "name": "Rohan Verma", "relative_name": "Rakesh Verma",
         "epic_no": "EPC0000002", "house_no": "20/B", "age": 25, "gender": "M",
         "address": "Street 2", "family_id": "F2", "state_id": 1, "ac_id": 1, "booth_id": 1},
        {"voter_id": "V3", "name": "Suresh Kumar", "relative_name": "Ramesh Kumar",
         "epic_no": "EPC0000003", "house_no": "30/C", "age": 45, "gender": "M",
         "address": "Street 3", "family_id": "F3", "state_id": 1, "ac_id": 1, "booth_id": 2},
        {"voter_id": "V4", "name": "Priya Singh", "relative_name": "Raj Singh",
         "epic_no": "EPC0000004", "house_no": "40/D", "age": 28, "gender": "F",
         "address": "Street 4", "family_id": "F4", "state_id": 1, "ac_id": 1, "booth_id": 2},
    ])


def test_exact_query_top_result():
    """Exact name query returns that voter as #1."""
    df = _make_test_df()
    index = build_index(df)
    results = rank("Rahul Sharma", index, top_k=10)
    assert len(results) > 0, "Expected at least one result"
    assert results[0][0] == "V1", f"Expected V1 first, got {results[0][0]}"


def test_phonetic_query():
    """Misspelt query 'Sooresh' retrieves voter 'Suresh Kumar'."""
    df = _make_test_df()
    index = build_index(df)
    results = rank("Sooresh", index, top_k=10)
    retrieved_ids = [r[0] for r in results]
    assert "V3" in retrieved_ids, f"Expected V3 in results, got {retrieved_ids}"


def test_scores_positive():
    """All returned BM25 scores are positive."""
    df = _make_test_df()
    index = build_index(df)
    results = rank("Suresh", index, top_k=10)
    assert len(results) > 0
    for doc_id, score in results:
        assert score > 0, f"Score for {doc_id} should be positive, got {score}"


def test_empty_query():
    """Empty query returns empty results."""
    df = _make_test_df()
    index = build_index(df)
    results = rank("", index, top_k=10)
    assert len(results) == 0, f"Expected empty results for empty query, got {len(results)}"


def test_substring_baseline():
    """Substring baseline finds exact substring matches."""
    df = _make_test_df()
    results = substring_search_baseline("Suresh", df, top_k=10)
    retrieved_ids = [r[0] for r in results]
    assert "V3" in retrieved_ids, f"Expected V3 in baseline results, got {retrieved_ids}"
