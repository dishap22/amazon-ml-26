"""Regression tests for conservative business-name normalisation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.preprocessing.normalize_names import (  # noqa: E402
    detect_script,
    name_tokens,
    normalize_name,
    normalize_name_parts,
    strip_legal_suffix,
)


def test_normalize_name_low_risk_rules():
    examples = [
        ("  Acmé, Inc.  ", "acme incorporated"),
        ("C 4 All Convnergibce [Inc]", "c 4 all convnergibce incorporated"),
        ("Cascade L.L.C.", "cascade llc"),
        ("Dream Management Pvt. Ltd.", "dream management private limited"),
        ("Miller & Sons, Co.", "miller and sons company"),
        ("Maines Mercator - 2061967355", "maines mercator"),
        ("Maestas Investors #7156", "maestas investors"),
    ]
    for raw, expected in examples:
        assert normalize_name(raw) == expected


def test_normalize_name_is_idempotent():
    raw = "  Ápex & Sons, L.L.C. #7156 "
    once = normalize_name(raw)
    assert normalize_name(once) == once


def test_suffix_is_retained_in_full_name_and_separated_in_parts():
    llc = normalize_name_parts("Cascade, LLC")
    inc = normalize_name_parts("Cascade Inc.")

    assert llc.name_norm == "cascade llc"
    assert inc.name_norm == "cascade incorporated"
    assert llc.name_norm != inc.name_norm
    assert llc.name_core == inc.name_core == "cascade"
    assert llc.legal_suffix == "llc"
    assert inc.legal_suffix == "incorporated"


def test_only_trailing_legal_tokens_are_stripped():
    assert strip_legal_suffix("Dream Management Private Limited") == "dream management"
    assert strip_legal_suffix("Limited Edition Books") == "limited edition books"
    assert strip_legal_suffix("Company Store LLC") == "company store"
    assert normalize_name("Co Op Market") == "co op market"
    assert normalize_name("Inc 500 Awards") == "incorporated 500 awards"


def test_tokens_keep_suffix_by_default():
    assert name_tokens("Apex Corp.") == ["apex", "corporation"]


def test_indic_marks_are_preserved_while_latin_accents_are_folded():
    raw = "Kármā आदित्य प्राइवेट लिमिटेड"
    normalized = normalize_name(raw)
    assert normalized == "karma आदित्य प्राइवेट लिमिटेड"
    assert detect_script(raw) == "mixed"
    assert detect_script("आदित्य एक्सपोर्ट्स") == "devanagari"


def test_website_gets_a_separate_glued_view():
    parts = normalize_name_parts("holymethodistchurch.com")
    assert parts.is_website
    assert parts.name_norm == "holymethodistchurch com"
    assert parts.name_glued == "holymethodistchurch"


def test_trade_name_markers_create_variants():
    for marker in ["DBA", "d/b/a", "F/K/A", "formerly", "trading as"]:
        parts = normalize_name_parts(f"Highland Fellowship {marker} Umbradrex")
        assert parts.name_variants == ("highland fellowship", "umbradrex")
        assert parts.name_norm


def test_symbols_accents_digit_letters_and_middle_legal_words():
    assert normalize_name("PR0MPT {Roya1}-Café [Ltd]") == "prompt royal cafe limited"
    assert normalize_name("Apex Ltd Center Services") == "apex limited center services"
    assert normalize_name("Saint Louis Supply Limited") == "st louis supply limited"
    assert strip_legal_suffix("Apex Ltd Center Services") == "apex limited center services"


def test_numbers_that_are_part_of_a_name_are_not_deleted():
    assert normalize_name("Studio 54 LLC") == "studio 54 llc"
    assert normalize_name("3943 Lincoln Drive Realty") == "3943 lincoln drive realty"


def test_non_string_input_is_rejected_instead_of_silently_corrupted():
    try:
        normalize_name(None)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("normalize_name(None) should raise TypeError")


if __name__ == "__main__":
    tests = [value for key, value in dict(globals()).items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")
