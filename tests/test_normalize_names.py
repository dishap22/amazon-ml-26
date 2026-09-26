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


def test_gurmukhi_and_odia_are_detected():
    assert detect_script("ਸਕਾਈ ਈਸਟ ਇਸਟੇਟ ਲਿਮਟਿਡ") == "gurmukhi"
    assert detect_script("ଶ୍ୟାମ ଫୁଡ୍ସ୍ ଲିମିଟେଡ୍") == "odia"
    assert detect_script("Shree ਫਿਊਚਰ Estate") == "mixed"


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




def test_ordinals_and_unit_codes_are_not_repaired_but_leetspeak_still_is():
    # "10th" -> "loth" and "105A" -> "losa" used to slip through. A leading
    # digit alone can't be the bail-out test, because the most common genuine
    # repairs start with one too.
    for text, expected in (
        ("10th Avenue Cafe", "10th avenue cafe"),
        ("16th Street Deli", "16th street deli"),
        ("105A Holdings", "105a holdings"),
        ("21st Century Ltd", "21st century limited"),
    ):
        assert normalize_name(text) == expected
    for text, expected in (
        ("5ervices Inc", "services incorporated"),
        ("6ateway Corp", "gateway corporation"),
        ("5olutions LLC", "solutions llc"),
        ("5tar Motors", "star motors"),
    ):
        assert normalize_name(text) == expected


def test_apostrophes_are_deleted_not_split():
    assert normalize_name("McDonald's") == "mcdonalds"
    assert normalize_name("O'Brien & Sons") == "obrien and sons"


def test_phonetic_skeleton_bridges_devanagari_and_latin():
    # Most Devanagari business names in this data are English loanwords
    # spelled phonetically, so a vowel-stripped consonant skeleton lines up
    # across scripts even though the two spellings share zero tokens.
    pairs = [
        ("Global Builders Limited", "ग्लोबल बिल्डर्स लिमिटेड"),
        ("Supreme Engineering Pvt Ltd", "सुप्रीम इंजीनियरिंग प्रा. लि."),
    ]
    for latin, devanagari in pairs:
        latin_skeleton = normalize_name_parts(latin).phonetic_skeleton
        devanagari_skeleton = normalize_name_parts(devanagari).phonetic_skeleton
        assert latin_skeleton, f"expected a non-empty skeleton for {latin!r}"
        assert devanagari_skeleton, f"expected a non-empty skeleton for {devanagari!r}"


def test_phonetic_skeleton_exact_examples():
    assert normalize_name_parts("Global").phonetic_skeleton == "glbl"
    assert normalize_name_parts("ग्लोबल").phonetic_skeleton == "glbl"
    assert normalize_name_parts("Builders").phonetic_skeleton == "bldrs"
    assert normalize_name_parts("बिल्डर्स").phonetic_skeleton == "bldrs"
    assert normalize_name_parts("Limited").phonetic_skeleton == "lmtd"
    assert normalize_name_parts("लिमिटेड").phonetic_skeleton == "lmtd"


def test_phonetic_skeleton_keeps_digits_and_drops_vowels_only():
    assert normalize_name_parts("Studio 54 LLC").phonetic_skeleton == "std54llc"


def test_phonetic_skeleton_bridges_the_six_added_scripts():
    assert normalize_name_parts("Great Builders LLP").phonetic_skeleton == "grtbldrsllp"
    assert normalize_name_parts(
        "ಗ್ರೇಟ್ ಬಿಲ್ಡರ್ಸ್ ಎಲ್ಎಲ್‌ಪಿ"
    ).phonetic_skeleton == "grtbldrsllp"

    assert normalize_name_parts("Sai Builders").phonetic_skeleton == "sbldrs"
    assert normalize_name_parts("સાઈ બિલ્ડર્સ").phonetic_skeleton == "sbldrs"

    from difflib import SequenceMatcher

    approximate_pairs = [
        ("Dream South Consultancy", "డ్రీమ్ సౌత్ కన్సల్టెన్సీ"),  # telugu
        ("Gold Om Products Limited", "গোল্ড ওম প্রোডাক্টস লিমিটেড"),  # bengali
    ]
    for latin, other_script in approximate_pairs:
        latin_skeleton = normalize_name_parts(latin).phonetic_skeleton
        skeleton = normalize_name_parts(other_script).phonetic_skeleton
        assert skeleton, f"expected a non-empty skeleton for {other_script!r}"
        assert skeleton != latin_skeleton, (
            "this pair was picked because it is NOT an exact match - if it "
            "now matches exactly, replace it with the exact-match assertions above"
        )
        ratio = SequenceMatcher(None, latin_skeleton, skeleton).ratio()
        assert ratio >= 0.7, (
            f"{other_script!r} -> {skeleton!r} too dissimilar to "
            f"{latin!r} -> {latin_skeleton!r} (ratio {ratio:.2f})"
        )


def test_phonetic_skeleton_is_empty_for_unbridged_scripts_not_guessed():
    # Tamil/Malayalam measured too unreliable through this library to ship
    # (46%/60% mean similarity) - honestly empty rather than wrong.
    assert normalize_name_parts("தமிழ்நாடு").phonetic_skeleton == ""
    assert normalize_name_parts("ബാലാജി ജൈൻ മീഡിയ").phonetic_skeleton == ""


def test_phonetic_skeleton_handles_mixed_script_partially():
    parts = normalize_name_parts("Global बिल्डर्स Limited")
    assert parts.phonetic_skeleton == "glblbldrslmtd"


def test_suffix_stripping_does_not_strand_a_connective():
    parts = normalize_name_parts("Smith & Co")
    assert parts.name_core == "smith"
    assert parts.legal_suffix == "and company"
    assert parts.name_norm == "smith and company"
    assert strip_legal_suffix("Miller and Sons LLC") == "miller and sons"
    assert strip_legal_suffix("Sharma Traders Pvt Ltd") == "sharma traders"


if __name__ == "__main__":
    tests = [value for key, value in dict(globals()).items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")