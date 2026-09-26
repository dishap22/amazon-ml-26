"""Tests for exact / token blocking over preprocessed records."""

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.blocking.candidate_generation import (  # noqa: E402
    build_target_index, generate_candidates, recall_ceiling, write_candidate_pairs,
)
from business_entity_resolution.blocking.exact_blocking import (  # noqa: E402
    STRATEGIES, SUBMITTED_STRATEGIES, block_keys, join_blocks,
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


def pairs_for(strategy, max_block=None):
    qr, qk = block_keys(QUERIES, strategy, query=True)
    tr, tk = block_keys(TARGETS, strategy)
    pairs, _ = join_blocks(qr, qk, tr, tk, max_block)
    q = QUERIES["entity_id"].to_pylist()
    t = TARGETS["entity_id"].to_pylist()
    return {(q[a], t[b]) for a, b in zip(pairs["q"], pairs["t"])}


def test_every_strategy_runs():
    for strategy in STRATEGIES:
        pairs_for(strategy)


def test_keys_never_cross_countries():
    for strategy in STRATEGIES:
        assert ("S1-1", "S3-2") not in pairs_for(strategy), strategy


def test_unseen_country_is_blocked_not_dropped():
    assert ("S1-3", "S2-2") in pairs_for("name_exact")


def test_house_number_leading_zeros_still_block():
    assert ("S1-1", "S2-1") in pairs_for("house_street")


def test_wildcard_state_reaches_address_less_targets():
    assert ("S1-2", "S3-1") in pairs_for("name_token_state")


def test_max_block_drops_oversized_blocks():
    assert pairs_for("name_token_state", max_block=1) >= {("S1-2", "S3-1")}
    assert pairs_for("name_token_state", max_block=0) == set()


def test_submitted_recipe_stops_at_house_street_and_ranks_matches():
    assert SUBMITTED_STRATEGIES[-1] == "house_street"
    assert "address_token" not in SUBMITTED_STRATEGIES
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
