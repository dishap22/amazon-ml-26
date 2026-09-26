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


def test_previously_missing_us_states_are_recognized():
    for name, code in (
        ("Michigan", "MI"), ("Hawaii", "HI"), ("Mississippi", "MS"),
        ("Nevada", "NV"), ("New Hampshire", "NH"), ("New Jersey", "NJ"),
    ):
        for state_text in (name, code):
            parts = normalize_address_parts(f"500 Main St, Somewhere, {state_text}", "US")
            assert parts.state == code, f"{state_text!r} should resolve to {code!r}"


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
    # Digit look-alike repair no longer runs on addresses (names only), so
    # "PR0MPT" is left alone; "rd" -> "road" via GENERIC_STREET_WORDS.
    assert normalize_address("PR0MPT Rd", "France") == "pr0mpt road"


def test_unambiguous_street_words_expand_on_every_country():
    # General postal vocabulary, not tuned on any split - so France and
    # unknown countries get it too, not just US/India.
    assert normalize_address("60 Bd Vauban, Lille", "France") == "60 boulevard vauban lille"
    assert normalize_address("32 Rte De La Joneliere", "France") == "32 route de la joneliere"
    assert normalize_address("45 Hauptstrasse Ave, Berlin", "Germany") == "45 hauptstrasse avenue berlin"
    # ...while the ambiguous ones stay on the US positional path: "St Louis"
    # must not become "street louis", and "Dr" must not become "drive" here.
    assert normalize_address("9 Market St, St Louis, MO", "US") == "9 market street st louis mo"
    assert normalize_address("Dr Reddy Rd, Hyderabad", "India") == "dr reddy road hyderabad"


def test_florida_and_nebraska_keep_their_state():
    # "fl" -> floor (_UNIT_DESIGNATORS) and "ne" -> northeast
    # (_US_DIRECTIONALS) used to run before state extraction, so every FL and
    # NE record lost its state: 6,406 US Source 1 rows, all of them FL or NE.
    for text, code in (("Miami, FL", "FL"), ("Omaha, NE", "NE")):
        parts = normalize_address_parts(f"123 Main St, {text}", "US")
        assert parts.state == code
        assert parts.address_norm.endswith(code.lower())
    # ...and the ZIP must not be misread as a unit via a bare "fl" marker.
    parts = normalize_address_parts("123 Main St, Miami, FL 33101", "US")
    assert (parts.state, parts.unit, parts.postal_code) == ("FL", "", "33101")


def test_apostrophes_are_deleted_not_split():
    # "St Mary's Rd" -> "st mary s rd" left a stray "s" that the US directional
    # map then expanded to "south".
    assert normalize_address("St Mary's Rd, Dallas, TX", "US") == "st marys road dallas tx"


def test_address_identifiers_survive_untouched():
    # Digit look-alike repair is names-only, so plot/flat/unit codes and
    # ordinal street names pass through intact. Before, these were corrupted
    # into unrelated words ("b106" -> "blog", "35th" -> "esth").
    assert normalize_address("Flat B106, MG Road, Pune", "India") == "flat b106 mg road pune"
    assert normalize_address("123 35th Avenue, Queens, NY", "US") == "123 35th avenue queens ny"
    assert normalize_address("Plot 106B, Sector 5", "India") == "plot 106b sector 5"
    # The cases the old edge-anchored exemption still got wrong:
    assert normalize_address("1stFloor, Phase1, Tower1", "India") == "1stfloor phase1 tower1"
    assert normalize_address("Pkt6, Ward6, 6Bis", "France") == "pkt6 ward6 6bis"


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


def test_saint_is_never_expanded_to_street():
    # "saint" folds to "st", and the ambiguous suffix map used to expand
    # that "st" to "street" whenever it landed last in its own component -
    # even when the word was never a street type to begin with.
    assert normalize_address("12 Rue Saint, Paris", "US") == "12 rue st paris"
    assert normalize_address("Church of Saint, Dallas, TX", "US") == "church of st dallas tx"


def test_unit_letter_is_not_read_as_a_direction():
    # "Unit E" used to have its "E" expanded to "East" by the directional
    # map, which ran over every component instead of just the street one.
    normalized = normalize_address("100 Main St, Unit E, Dallas, TX", "US")
    assert normalized == "100 main street unit e dallas tx"


def test_embedded_placeholder_is_dropped_alongside_real_text():
    # Only a whole-chunk placeholder was dropped before; one sitting next to
    # real text in the same chunk used to survive as an ordinary word.
    normalized = normalize_address("45 Oak Rd, null Suite 2, Reno, NV", "US")
    assert normalized == "45 oak road suite 2 reno nv"


def test_embedded_na_is_dropped_without_eating_real_letters():
    # "N/A" embedded mid-chunk used to split into the bare tokens "n"/"a"
    # once punctuation was cleaned, too collision-prone to strip blindly - a
    # real directional "N" or unit letter "A" would also match. The literal
    # slash/dot separator is what makes this safe to catch specifically.
    for variant in ("N/A", "N.A.", "n / a"):
        assert normalize_address(
            f"45 Oak Rd, {variant} Suite 2, Reno, NV", "US"
        ) == "45 oak road suite 2 reno nv"
    # Real directionals and unit letters must survive untouched.
    assert normalize_address("100 Main St, Unit A, Dallas, TX", "US") == (
        "100 main street unit a dallas tx"
    )
    assert normalize_address("500 N Elm St, Dallas, TX", "US") == (
        "500 north elm street dallas tx"
    )


def test_city_is_found_by_content_even_when_chunks_are_shuffled():
    # Comma-chunks are randomly shuffled in ~20% of records; picking the city
    # by position (left of the state) is wrong on those. These are the exact
    # shuffled examples from the preprocessing handoff notes.
    assert normalize_address_parts(
        "Washington, 3114 Wisconsin Avenue, DC, Unit 203", "US"
    ).city == "washington"
    assert normalize_address_parts(
        "Norwich, CT, 59 Grant Court", "US"
    ).city == "norwich"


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
