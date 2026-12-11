"""Tests for rollguard.phonetics — Double Metaphone encoder."""
from rollguard.phonetics import double_metaphone


def test_basic_encoding():
    """Common names produce non-empty codes."""
    primary, secondary = double_metaphone("Ramesh")
    assert primary != "", f"Expected non-empty primary code for 'Ramesh', got '{primary}'"


def test_similar_sounding():
    """'Suresh' and 'Sooresh' share at least one phonetic code."""
    p1, s1 = double_metaphone("Suresh")
    p2, s2 = double_metaphone("Sooresh")
    codes1 = {p1, s1} - {""}
    codes2 = {p2, s2} - {""}
    assert codes1 & codes2, (
        f"'Suresh' codes {codes1} and 'Sooresh' codes {codes2} share no common code"
    )


def test_kumar_variants():
    """'Kumar' and 'Kr' share at least one phonetic code."""
    p1, s1 = double_metaphone("Kumar")
    p2, s2 = double_metaphone("Kr")
    codes1 = {p1, s1} - {""}
    codes2 = {p2, s2} - {""}
    assert codes1 & codes2, (
        f"'Kumar' codes {codes1} and 'Kr' codes {codes2} share no common code"
    )


def test_mohammad_variants():
    """'Mohammad' and 'Mohd' share at least one phonetic code."""
    p1, s1 = double_metaphone("Mohammad")
    p2, s2 = double_metaphone("Mohd")
    codes1 = {p1, s1} - {""}
    codes2 = {p2, s2} - {""}
    assert codes1 & codes2, (
        f"'Mohammad' codes {codes1} and 'Mohd' codes {codes2} share no common code"
    )


def test_empty_input():
    """Empty string returns empty codes."""
    p, s = double_metaphone("")
    assert p == "" and s == ""


def test_none_input():
    """None returns empty codes."""
    p, s = double_metaphone(None)
    assert p == "" and s == ""
