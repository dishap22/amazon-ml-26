"""Tests for exact / token blocking over preprocessed records."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.blocking.candidate_generation import (  # noqa: E402
    MISSING_ADDRESS_SCORE, build_target_index, generate_candidates,
    generate_ranked_candidates, rank_scores, recall_ceiling, write_candidate_pairs,
)
from business_entity_resolution.blocking.exact_blocking import (  # noqa: E402
    STATE_STRATEGIES, STRATEGIES, SUBMITTED_STRATEGIES, block_keys, coarse_skeleton,
    join_blocks,
)
from business_entity_resolution.preprocessing import preprocess_records  # noqa: E402


def table(rows) -> pa.Table:
    raw = pd.DataFrame(rows, columns=["entity_id", "business_name",
                                      "business_address", "country"])
    return pa.Table.from_pandas(preprocess_records(raw), preserve_index=False)


QUERIES = table([
    ("S1-1", "Prime Money Inc", "17560 Ellis Road, Tahlequah, OK", "US"),
    ("S1-2", "Vision Center", "5115 Bridle Creek Way, Hilliard, OH", "US"),
    ("S1-3", "Cafe Lumiere", "12 Rue Victor Hugo, Lyon", "France"),
])
TARGETS = table([
    ("S2-1", "PRIME MONEY", "TAHLEQUAH, OK, 0017560 ELLIS RD", "US"),
    ("S3-1", "Vision Center LLC Industries", "", "US"),       # no address
    ("S3-2", "Prime Money", "17560 Ellis Road, Tahlequah, OK", "India"),
    ("S2-2", "Café Lumière", "12 rue Victor Hugo, Lyon", "France"),
])


def _keys_for(strategy, records=None):
    _rows, keys = block_keys(TARGETS if records is None else records, strategy)
    return {key for key in keys.to_pylist() if key}


def _with_state(records, value):
    index = records.schema.get_field_index("state")
    return records.set_column(index, "state",
                              pa.array([value] * len(records), pa.large_string()))


def pairs_for(strategy, max_block=None, queries=None, targets=None):
    queries = QUERIES if queries is None else queries
    targets = TARGETS if targets is None else targets
    qr, qk = block_keys(queries, strategy, query=True)
    tr, tk = block_keys(targets, strategy)
    pairs, _ = join_blocks(qr, qk, tr, tk, max_block)
    q = queries["entity_id"].to_pylist()
    t = targets["entity_id"].to_pylist()
    return {(q[a], t[b]) for a, b in zip(pairs["q"], pairs["t"])}


def test_every_strategy_runs():
    for strategy in STRATEGIES:
        pairs_for(strategy)


def test_strategy_list_is_unique_and_covers_the_submission():
    assert len(STRATEGIES) == len(set(STRATEGIES)) == 16
    assert set(SUBMITTED_STRATEGIES) <= set(STRATEGIES)


def test_keys_never_cross_countries():
    for strategy in STRATEGIES:
        assert ("S1-1", "S3-2") not in pairs_for(strategy), strategy


def test_unseen_country_is_blocked_not_dropped():
    assert ("S1-3", "S2-2") in pairs_for("name_exact")


def test_house_number_leading_zeros_still_block():
    assert ("S1-1", "S2-1") in pairs_for("house_street")


def test_wildcard_state_reaches_address_less_targets():
    assert ("S1-2", "S3-1") in pairs_for("name_token_state")


def test_max_block_drops_oversized_blocks_but_keeps_small_ones():
    query_rows = np.array([0, 1])
    query_keys = pa.array(["a", "b"], pa.large_string())
    target_rows = np.array([0, 1, 2])
    target_keys = pa.array(["a", "a", "b"], pa.large_string())

    def join(max_block):
        pairs, sizes = join_blocks(query_rows, query_keys, target_rows,
                                   target_keys, max_block)
        found = {(int(q), int(t)) for q, t in zip(pairs["q"], pairs["t"])}
        return found, sorted(sizes.tolist())

    assert join(None)[0] == {(0, 0), (0, 1), (1, 2)}
    assert join(2)[0] == {(0, 0), (0, 1), (1, 2)}
    # Block "a" holds 2 targets and goes; the size-1 block "b" must survive.
    assert join(1)[0] == {(1, 2)}
    assert join(0)[0] == set()
    # sizes reports the blocks as they were, before the cap removed any.
    assert all(join(cap)[1] == [1, 2] for cap in (None, 0, 1, 2))


def test_ranked_candidates_keep_vote_counts_beside_the_same_ids():
    empty = TARGETS.slice(0, 0)
    ranked = generate_ranked_candidates(QUERIES, TARGETS, empty, top_k=5)
    plain = generate_candidates(QUERIES, TARGETS, empty, top_k=5)
    for entity_id, rows in ranked.items():
        assert [candidate_id for candidate_id, _votes in rows] == plain[entity_id]
        assert all(votes >= 1 for _candidate_id, votes in rows)
    prime = dict(ranked["S1-1"])
    assert prime["S2-1"] >= 2


def test_submitted_recipe_uses_every_strategy_and_ranks_matches():
    assert set(SUBMITTED_STRATEGIES) == set(STRATEGIES)
    raw_queries = pa.Table.from_pandas(preprocess_records(pd.DataFrame([
        ("S1-1", "Prime Money Inc", "17560 Ellis Road, Tahlequah, OK", "US"),
        ("S1-3", "Cafe Lumiere", "12 Rue Victor Hugo, Lyon", "France"),
    ], columns=["entity_id", "business_name", "business_address", "country"])), preserve_index=False)
    raw_targets = pa.Table.from_pandas(preprocess_records(pd.DataFrame([
        ("S2-1", "PRIME MONEY", "TAHLEQUAH, OK, 0017560 ELLIS RD", "US"),
        ("S2-2", "Café Lumière", "12 rue Victor Hugo, Lyon", "France"),
        ("S3-9", "Unrelated Shop", "1 Other Road, Paris", "France"),
    ], columns=["entity_id", "business_name", "business_address", "country"])), preserve_index=False)
    found = generate_candidates(
        raw_queries, raw_targets.slice(0, 2), raw_targets.slice(2, 1), top_k=1,
    )
    assert found["S1-1"] == ["S2-1"]
    assert found["S1-3"] == ["S2-2"]


def test_glued_is_the_only_key_for_a_state_and_suffix_disagreement():
    # Andhra Pradesh vs Telangana, plus a different city, house number and
    # legal suffix -- every other strategy pins down at least one of those.
    queries = table([("S1-5", "Kalyan Jewellers Inc",
                      "1 MG Road, Hyderabad, Telangana", "India")])
    targets = table([("S3-5", "Kalyan Jewellers Limited",
                      "9 MG Road, Secunderabad, Andhra Pradesh", "India")])
    for strategy in STRATEGIES:
        found = ("S1-5", "S3-5") in pairs_for(strategy, queries=queries,
                                              targets=targets)
        assert found == (strategy == "glued"), strategy


def test_core_state_ignores_the_legal_suffix():
    assert ("S1-1", "S2-1") in pairs_for("core_state")
    # "prime money incorporated" vs "prime money": name_exact needs both.
    assert ("S1-1", "S2-1") not in pairs_for("name_exact")


def test_variants_state_emits_one_key_per_dba_alias():
    queries = table([("S1-3", "Cafe Lumiere", "12 Rue Victor Hugo, Lyon", "France")])
    targets = table([("S2-3", "Lumiere Group DBA Cafe Lumiere",
                      "5 Place Bellecour, Lyon", "France")])
    # One row, two keys -- and, contrary to the branch comment, name_norm
    # ("lumiere group dba cafe lumiere") is NOT one of them.
    assert _keys_for("variants_state", targets) == {"France|*|lumiere group",
                                                    "France|*|cafe lumiere"}
    assert ("S1-3", "S2-3") in pairs_for("variants_state", queries=queries,
                                         targets=targets)
    for strategy in ("name_exact", "core_state", "glued_state"):
        assert ("S1-3", "S2-3") not in pairs_for(strategy, queries=queries,
                                                 targets=targets), strategy


def test_name_token_house_needs_a_house_number():
    assert ("S1-1", "S2-1") in pairs_for("name_token_house")
    # S3-1 has no address at all, so no house number and therefore no key --
    # name_token_state is what covers that record instead.
    assert ("S1-2", "S3-1") not in pairs_for("name_token_house")
    assert ("S1-2", "S3-1") in pairs_for("name_token_state")


def test_name_token_city_needs_a_city():
    assert ("S1-1", "S2-1") in pairs_for("name_token_city")
    # No wildcard city, so the address-less S3-1 emits no key at all.
    assert not _keys_for("name_token_city",
                         table([("S3-1", "Vision Center LLC Industries", "", "US")]))
    assert ("S1-2", "S3-1") not in pairs_for("name_token_city")


def test_house_city_keys_need_all_four_components():
    assert _keys_for("house_city") == {"US|OK|tahlequah|17560", "France|*|lyon|12"}
    assert ("S1-1", "S2-1") in pairs_for("house_city")
    # S3-1 has neither city nor house number; S3-2's city is unresolved.
    assert ("S1-2", "S3-1") not in pairs_for("house_city")


def test_address_token_needs_a_longer_word_than_house_street():
    # min_len 4 against house_street's 3: "rue" blocks in one, not the other.
    assert "France|*|12|rue" in _keys_for("house_street")
    assert "France|rue" not in _keys_for("address_token")
    assert "France|*|rue" not in _keys_for("address_token_state")
    assert "France|lyon" in _keys_for("address_token")


def test_state_strategies_are_exactly_the_strategies_reading_state():
    for strategy in STRATEGIES:
        one = _keys_for(strategy, _with_state(TARGETS, "AA"))
        two = _keys_for(strategy, _with_state(TARGETS, "BB"))
        assert one, strategy
        assert (one != two) == (strategy in STATE_STRATEGIES), strategy


def test_address_keys_survive_a_missing_state():
    # These strategies read the raw state column and emitted no key at all
    # when it was unparseable, silently dropping the highest-recall pass for
    # the records that most needed it. They key under "*" instead.
    for strategy in STATE_STRATEGIES:
        assert ("S1-3", "S2-2") in pairs_for(strategy), strategy


def test_digit_variants_block_on_indian_locality_numbers():
    # Different city and a house number written two ways; "sector 22" is all
    # the two rows share, and alpha-only tokenisation throws it away.
    queries = table([("S1-4", "Sharma Stores", "Plot 74, Sector 22, Noida, UP", "India")])
    targets = table([("S3-4", "Sharma Stores", "74, Sector 22, Kanpur, UP", "India")])
    for strategy in ("house_street_num", "address_token_state_num"):
        assert ("S1-4", "S3-4") in pairs_for(strategy, queries=queries,
                                             targets=targets), strategy
    for strategy in ("house_street", "address_token_state"):
        assert ("S1-4", "S3-4") not in pairs_for(strategy, queries=queries,
                                                 targets=targets), strategy


def test_digit_tokens_shorter_than_the_floor_are_dropped():
    records = table([("S3-6", "Sharma Stores", "Plot 7, Sector 22, Noida, UP", "India")])
    keys = _keys_for("address_token_state_num", records)
    assert "India|UP|22" in keys
    # One digit is noise rather than a locality number: digit_min_len is 2.
    assert "India|UP|7" not in keys


def test_target_index_matches_rebuilt_keys():
    source2 = TARGETS.slice(0, 2)
    source3 = TARGETS.slice(2, 2)
    direct = generate_candidates(QUERIES, source2, source3, top_k=5)
    indexed = generate_candidates(
        QUERIES, source2, source3, top_k=5,
        target_index=build_target_index(source2, source3),
    )
    assert indexed == direct


def test_candidate_file_rejects_a_non_source_id():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "candidate_pairs.tsv"
        try:
            write_candidate_pairs({"S1-1": ["S4-1"]}, path)
        except ValueError as error:
            assert "S4-1" in str(error)
        else:
            raise AssertionError("a non Source 2/3 id should be rejected")


def test_candidate_file_keeps_every_source1_row_and_rank_order(tmp_path=None):
    from pathlib import Path
    import tempfile
    pairs = {"S1-1": ["S3-2", "S2-1", "S2-1"]}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "candidate_pairs.tsv"
        write_candidate_pairs(pairs, path, source1_ids=["S1-1", "S1-2"])
        text = path.read_text(encoding="utf-8")
    assert text == (
        "source1_entity_id\tcandidate_entity_ids\n"
        "S1-1\tS3-2,S2-1\n"
        "S1-2\t\n"
    )
    assert recall_ceiling(pairs, {"S1-1": {"S2-1", "S9-9"}, "S1-2": set()}) == 0.5


def test_coarse_skeleton_bridges_latin_and_indic_spellings():
    records = table([
        ("S2-1", "Sharma Medical Stores", "", "India"),
        ("S2-2", "शर्मा मेडिकल स्टोर्स", "", "India"),
        ("S2-3", "Chandra Traders", "", "India"),
        ("S2-4", "चंद्र ट्रेडर्स", "", "India"),
        ("S2-5", "முருகன் ஸ்டோர்ஸ்", "", "India"),
    ])
    skeletons = coarse_skeleton(records).to_pylist()
    assert skeletons[0] == skeletons[1]
    # Latin "ch" and Devanagari च agree; a Latin lone c would have become k.
    assert skeletons[2] == skeletons[3]
    # Tamil has no skeleton, so it emits no phonetic key.
    assert skeletons[4] is None


def test_phonetic_state_pairs_a_name_across_scripts_in_one_state():
    queries = table([("S1-7", "Aditya Traders", "12 MG Road, Lucknow, Uttar Pradesh", "India")])
    targets = table([
        ("S2-7", "आदित्य ट्रेडर्स", "Lucknow, Uttar Pradesh", "India"),
        ("S2-8", "आदित्य ट्रेडर्स", "Patna, Bihar", "India"),
    ])
    found = pairs_for("phonetic_state", queries=queries, targets=targets)
    assert ("S1-7", "S2-7") in found
    assert ("S1-7", "S2-8") not in found
    assert ("S1-7", "S2-7") not in pairs_for("name_exact", queries=queries, targets=targets)


def test_ranking_compares_skeletons_only_across_scripts():
    from rapidfuzz import fuzz
    queries = table([
        ("S1-1", "Aditya Traders", "", "India"),
        ("S1-2", "Rama Stores", "", "India"),
    ])
    targets = table([
        ("S2-1", "आदित्य ट्रेडर्स", "", "India"),
        ("S2-2", "Ramu Stores", "", "India"),
    ])
    # Every address is blank, so each pair also gets the missing-address score.
    scores = rank_scores(queries, targets, [0, 1], [0, 1], [0, 0]) - MISSING_ADDRESS_SCORE
    # Cross-script: identical skeletons, where name_norm similarity is 0.
    assert scores[0] == 100
    # Same script: Rama and Ramu share a skeleton, but the name score is kept.
    expected = fuzz.token_set_ratio("rama stores", "ramu stores")
    assert expected < 100 and abs(scores[1] - expected) < 1e-3


def test_a_missing_address_is_unknown_not_a_mismatch():
    from rapidfuzz import fuzz
    queries = table([("S1-1", "Ridge Planet Corp", "12 Oak Street, Dallas, TX", "US")])
    targets = table([
        ("S2-1", "Ridge Planet Corp", "", "US"),
        ("S2-2", "Ridge Planet Corp", "40 Elm Street, Plano, TX", "US"),
    ])
    scores = rank_scores(queries, targets, [0, 0], [0, 1], [0, 0])
    assert scores[0] == 100 + MISSING_ADDRESS_SCORE
    present = fuzz.token_set_ratio(queries["address_norm"][0].as_py(),
                                   targets["address_norm"][1].as_py())
    assert abs(scores[1] - (100 + present)) < 1e-3


def test_unknown_strategy_raises():
    try:
        block_keys(QUERIES, "nope")
    except ValueError as error:
        assert "nope" in str(error)
    else:
        raise AssertionError("unknown strategy should raise ValueError")


if __name__ == "__main__":
    tests = [value for key, value in dict(globals()).items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")
