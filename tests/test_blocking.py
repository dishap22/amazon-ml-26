"""Tests for exact / token blocking over preprocessed records."""

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.blocking.exact_blocking import (  # noqa: E402
    STRATEGIES, block_keys, join_blocks,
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
