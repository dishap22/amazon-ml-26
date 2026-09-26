"""Pairwise feature tests. Run with `python tests/test_features.py`."""

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.features import (  # noqa: E402
    FEATURE_COLUMNS, build_features, build_labels, fit_token_weights, iter_pairs,
)
from business_entity_resolution.features.address_features import (  # noqa: E402
    postal_code_match, token_overlap,
)
from business_entity_resolution.features.name_features import (  # noqa: E402
    jaccard_tokens, levenshtein_ratio, name_feature_vector, weighted_jaccard,
)
from business_entity_resolution.preprocessing import preprocess_records  # noqa: E402


def _lookup(rows):
    frame = preprocess_records(pd.DataFrame(
        rows, columns=["entity_id", "business_name", "business_address", "country"],
    ))
    return frame.set_index("entity_id")


def _value(frame, column):
    value = frame.iloc[0][column]
    return None if pd.isna(value) else value


def test_missing_name_is_unknown_not_zero():
    features = name_feature_vector("", "Prime Money")
    assert features["name_exact"] is None
    assert features["name_jaccard"] is None
    assert features["name_levenshtein"] is None
    assert features["name_either_missing"] == 1.0
    assert jaccard_tokens("", "Prime") is None
    assert levenshtein_ratio("", "Prime") is None


def test_missing_suffix_is_unknown():
    features = name_feature_vector("Prime Money Inc", "Prime Money")
    assert features["name_core_exact"] == 1.0
    assert features["name_suffix_agree"] is None


def test_suffix_difference_does_not_hide_the_same_core():
    features = name_feature_vector("Prime Money Inc", "Prime Money LLC")
    assert features["name_core_exact"] == 1.0
    assert features["name_suffix_agree"] == 0.0
    assert features["name_exact"] == 0.0


def test_incorporated_and_inc_agree_after_normalisation():
    features = name_feature_vector("Prime Money Inc", "Prime Money Incorporated")
    assert features["name_exact"] == 1.0
    assert features["name_suffix_agree"] == 1.0


def test_rare_shared_token_counts_more_than_a_common_word():
    weights = {"services": 0.1, "cascade": 5.0, "bakery": 5.0, "__unseen__": 5.0}
    common = weighted_jaccard({"cascade", "services"}, {"other", "services"}, weights)
    rare = weighted_jaccard({"cascade", "bakery"}, {"cascade", "shop"}, weights)
    assert rare > common


def test_token_weights_give_unseen_tokens_the_highest_weight():
    weights = fit_token_weights(["cascade services", "other services"])
    assert weights["services"] < weights["cascade"]
    assert weights["__unseen__"] > weights["cascade"]


def test_state_or_house_disagreement_stays_a_feature():
    lookup = _lookup([
        ("S1-1", "Prime Money", "17560 Ellis Road, Hyderabad, Andhra Pradesh 500001", "India"),
        ("S2-1", "Prime Money", "17561 Ellis Road, Hyderabad, Telangana 500001", "India"),
    ])
    frame = build_features([("S1-1", "S2-1")], lookup)
    assert list(frame.columns) == FEATURE_COLUMNS
    assert frame.loc[0, "addr_state_agree"] == 0.0
    assert frame.loc[0, "addr_house_agree"] == 0.0
    assert frame.loc[0, "addr_city_agree"] == 1.0
    assert frame.loc[0, "addr_postal_agree"] == 1.0
    assert frame.loc[0, "name_exact"] == 1.0


def test_blank_address_is_missing_rather_than_a_mismatch():
    lookup = _lookup([
        ("S1-1", "Vision Center", "", "US"),
        ("S2-1", "Vision Center", "5115 Bridle Creek Way, Hilliard, OH 43026", "US"),
    ])
    frame = build_features([("S1-1", "S2-1")], lookup)
    assert _value(frame, "addr_jaccard") is None
    assert _value(frame, "addr_state_agree") is None
    assert frame.loc[0, "addr_either_missing"] == 1.0
    assert frame.loc[0, "name_exact"] == 1.0


def test_france_passes_through_without_a_state_or_postal_guess():
    overlap = token_overlap(
        "12 Rue Victor Hugo, Lyon", "12 rue Victor Hugo, Lyon", "France",
    )
    assert overlap == 1.0
    assert postal_code_match(
        "12 Rue Victor Hugo, Lyon", "12 rue Victor Hugo, Lyon", "France",
    ) is None
    lookup = _lookup([
        ("S1-1", "Cafe Lumiere", "12 Rue Victor Hugo, Lyon", "France"),
        ("S2-1", "Cafe Lumiere", "12 rue Victor Hugo, Lyon", "France"),
    ])
    frame = build_features([("S1-1", "S2-1")], lookup)
    assert _value(frame, "addr_state_agree") is None
    assert _value(frame, "addr_postal_agree") is None
    assert frame.loc[0, "addr_house_agree"] == 1.0
    assert not math.isnan(frame.loc[0, "addr_jaccard"])


def test_record_features_match_the_raw_string_version():
    lookup = _lookup([
        ("S1-1", "Prime Money Inc", "17560 Ellis Road, Tahlequah, OK 74464", "US"),
        ("S2-1", "Prime Money", "17560 Ellis Road, Tahlequah, OK 74464", "US"),
    ])
    from_records = build_features([("S1-1", "S2-1")], lookup).iloc[0]
    from_strings = name_feature_vector("Prime Money Inc", "Prime Money")
    assert from_records["name_core_exact"] == from_strings["name_core_exact"]
    assert pd.isna(from_records["name_suffix_agree"]) and from_strings["name_suffix_agree"] is None


def test_labels_follow_pair_order_and_candidate_expansion():
    candidates = {"S1-1": ["S2-1", "S2-9"], "S1-2": []}
    pairs = list(iter_pairs(candidates))
    labels = build_labels(pairs, {"S1-1": {"S2-1"}})
    assert pairs == [("S1-1", "S2-1"), ("S1-1", "S2-9")]
    assert list(labels) == [1.0, 0.0]


if __name__ == "__main__":
    tests = [value for key, value in dict(globals()).items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")
