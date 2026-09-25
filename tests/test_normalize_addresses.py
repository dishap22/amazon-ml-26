"""Regression tests for conservative country-aware address normalisation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.preprocessing.normalize_addresses import (  # noqa: E402
    address_tokens,
    extract_postal_code,
    normalize_address,
    normalize_address_parts,
)


def test_us_address_components_and_abbreviations():
    parts = normalize_address_parts(
        "1014 S 2nd St, Unit 707, Louisville, KY",
        "US",
    )
    assert parts.raw == "1014 S 2nd St, Unit 707, Louisville, KY"
    assert parts.address_norm == (
        "1014 south 2nd street unit 707 louisville ky"
    )
    assert parts.house_number == "1014"
    assert parts.unit == "707"
    assert parts.city == "louisville"
    assert parts.state == "KY"


def test_us_full_state_and_zip_are_extracted():
    parts = normalize_address_parts(
        "25 W Main Rd, Austin, Texas 78701",
        "United States",
    )
    assert parts.house_number == "25"
    assert parts.postal_code == "78701"
    assert parts.state == "TX"
    assert parts.city == "austin"


def test_ambiguous_st_is_only_expanded_as_a_street_suffix():
    normalized = normalize_address("9 Market St, St Louis, MO", "US")
    assert normalized == "9 market street st louis mo"


def test_india_components_state_alias_and_native_script():
    parts = normalize_address_parts(
        "H.NO. 00127, MG Rd, Bengaluru, ಕರ್ನಾಟಕ",
        "India",
    )
    assert parts.house_number == "127"
    assert parts.address_norm == "h no 00127 mg road bengaluru ಕರ್ನಾಟಕ"
    assert parts.city == "bengaluru"
    assert parts.state == "KA"


def test_india_landmark_terms_and_pin():
    normalized = normalize_address(
        "Plot No 14, Nr Metro, Opp Water Tank, Delhi 110001",
        "IN",
    )
    assert normalized == (
        "plot no 14 near metro opposite water tank delhi 110001"
    )
    assert extract_postal_code(normalized, "India") == "110001"


def test_rightmost_state_wins_when_noisy_address_contains_multiple_states():
    parts = normalize_address_parts(
        "Vittal Road, Ka, Mangaluru, Dakshina Kannada, Maharashtra",
        "India",
    )
    assert parts.state == "MH"
    assert parts.city == "dakshina kannada"


def test_placeholder_components_are_removed_but_other_text_is_kept():
    normalized = normalize_address(
        "8533 Woodstock Rd, null, Belvidere, N/A, IL",
        "US",
    )
    assert normalized == "8533 woodstock road belvidere il"


def test_po_box_and_unit_are_separate_fields():
    parts = normalize_address_parts(
        "PO Box 6009, 1 Ivanhoe Ave, Suite B, Cincinnati, OH",
        "US",
    )
    assert parts.po_box == "6009"
    assert parts.unit == "b"
    assert parts.state == "OH"
    assert parts.city == "cincinnati"


def test_double_hash_junk_is_not_misread_as_a_unit():
    parts = normalize_address_parts("##420 Kasserman Switch Road, TX", "US")
    assert parts.house_number == "420"
    assert parts.unit == ""


def test_french_accents_symbols_and_saint_use_generic_rules():
    normalized = normalize_address("12 Rue Saint-Honoré, Café René, {Paris}", "France")
    assert normalized == "12 rue st honore cafe rene paris"
    assert normalize_address("PR0MPT Rd", "France") == "prompt rd"


def test_indian_mixed_script_and_landmarks_are_preserved():
    normalized = normalize_address(
        "H.No. 14, Nr. मेट्रो स्टेशन, Opp. Water Tank, Bengaluru",
        "India",
    )
    assert normalized == "h no 14 near मेट्रो स्टेशन opposite water tank bengaluru"


def test_unknown_country_uses_generic_fallback_without_us_rules():
    parts = normalize_address_parts("12 Rue St. Jean, Paris", "France")
    assert parts.address_norm == "12 rue st jean paris"
    assert parts.country == "France"
    assert parts.state == ""
    assert parts.postal_code == ""
    assert not parts.address_missing


def test_blank_and_type_handling():
    assert normalize_address_parts(" , null, N/A ", "India").address_missing
    assert address_tokens("", "US") == []
    try:
        normalize_address(None, "US")  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("normalize_address(None) should raise TypeError")


if __name__ == "__main__":
    tests = [value for key, value in dict(globals()).items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")
