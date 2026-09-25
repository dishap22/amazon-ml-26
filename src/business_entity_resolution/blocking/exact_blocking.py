"""Exact blocking: group records by an exactly-matching key.

Every strategy is built from the preprocessed columns (see
docs/preprocessing.md) and is vectorised with pyarrow so it runs over the
10M-row Source 2/3 tables. A strategy may emit several keys per record
(token blocking); a record with a missing component emits no key for it.

Every key starts with the country, so records from different countries never
share a block, and an unseen country (France in test) gets its own blocks
instead of being dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

# Address tokens that carry no locating power: street types, directionals,
# unit words. Numbers are excluded separately. Kept short and train-derived.
ADDRESS_STOPWORDS = {
    "road", "street", "st", "avenue", "ave", "drive", "lane", "court", "place",
    "boulevard", "way", "highway", "hwy", "circle", "trail", "parkway", "north",
    "south", "east", "west", "northeast", "northwest", "southeast", "southwest",
    "suite", "unit", "apartment", "floor", "building", "near", "opposite",
    "main", "cross", "nagar", "colony", "sector", "po", "box", "the", "and",
}

# Name tokens too common to block on even inside one state.
NAME_STOPWORDS = {
    "the", "and", "of", "s", "co", "company", "incorporated", "limited", "llc",
    "private", "pvt", "corporation", "corp", "services", "service", "center",
    "group", "enterprises", "india", "com", "www",
}


def _col(table: pa.Table, name: str) -> pa.Array:
    """Column as one array, with empty strings turned into nulls (= missing)."""
    arr = table[name].combine_chunks().cast(pa.large_string())
    return pc.if_else(pc.equal(arr, ""), pa.scalar(None, pa.large_string()), arr)


def _join(*parts: pa.Array) -> pa.Array:
    """`country|a|b` ... -- null if any part is missing."""
    return pc.binary_join_element_wise(*parts, pa.scalar("|", pa.large_string()))


def _tokens(arr: pa.Array, min_len: int, stopwords: set[str],
            alpha_only: bool) -> tuple[np.ndarray, pa.Array]:
    """Explode a string column into (row index, token), filtered."""
    lists = pc.split_pattern(arr, " ")
    rows = pc.list_parent_indices(lists)
    toks = pc.list_flatten(lists)
    keep = pc.and_(pc.greater_equal(pc.utf8_length(toks), min_len),
                   pc.invert(pc.is_in(toks, pa.array(sorted(stopwords)))))
    if alpha_only:
        keep = pc.and_(keep, pc.invert(pc.match_substring_regex(toks, r"\d")))
    keep = pc.fill_null(keep, False)
    return (pc.filter(rows, keep).to_numpy(zero_copy_only=False),
            pc.filter(toks, keep))


def _take(arr: pa.Array, rows: np.ndarray) -> pa.Array:
    return pc.take(arr, pa.array(rows))


# Strategies whose key includes the state. A record with no state (usually no
# address at all) is keyed under state "*", and queries probe "*" as well, so
# an address-less target is not silently unreachable.
STATE_STRATEGIES = {"core_state", "glued_state", "variants_state",
                    "name_token_state", "name_prefix_state",
                    "address_token_state"}


def _keys(table: pa.Table, strategy: str,
          state: pa.Array) -> tuple[np.ndarray, pa.Array]:
    country = _col(table, "country")
    all_rows = np.arange(len(table))

    if strategy == "name_exact":
        keys = _join(country, _col(table, "name_norm"))
    elif strategy == "core_state":
        keys = _join(country, state, _col(table, "name_core"))
    elif strategy == "glued_state":
        keys = _join(country, state, _col(table, "name_glued"))
    elif strategy == "variants_state":
        # name_variants: DBA/FKA forms joined by \x1f (includes name_norm).
        lists = pc.split_pattern(_col(table, "name_variants"), "\x1f")
        rows = pc.list_parent_indices(lists).to_numpy(zero_copy_only=False)
        keys = _join(_take(country, rows), _take(state, rows),
                     pc.list_flatten(lists))
        return rows, keys
    elif strategy == "name_token_state":
        # Token blocking: share any non-trivial name-core token within a state.
        rows, toks = _tokens(_col(table, "name_core"), 3, NAME_STOPWORDS, False)
        keys = _join(_take(country, rows), _take(state, rows), toks)
        return rows, keys
    elif strategy == "name_prefix_state":
        # First 5 glued characters: survives suffix noise and late typos.
        keys = _join(country, state,
                     pc.utf8_slice_codeunits(_col(table, "name_glued"), 0, 5))
    elif strategy == "name_token_city":
        rows, toks = _tokens(_col(table, "name_core"), 3, NAME_STOPWORDS, False)
        keys = _join(_take(country, rows), _take(_col(table, "city"), rows), toks)
        return rows, keys
    elif strategy == "house_street":
        # Same house number and a shared street/locality word in a state.
        rows, toks = _tokens(_col(table, "address_norm"), 3,
                             ADDRESS_STOPWORDS, True)
        keys = _join(_take(country, rows), _take(_col(table, "state"), rows),
                     _take(_col(table, "house_number"), rows), toks)
        return rows, keys
    elif strategy == "house_city":
        keys = _join(country, _col(table, "state"), _col(table, "city"),
                     _col(table, "house_number"))
    elif strategy == "address_token_state":
        # Rare address word (street, colony, landmark) within a state; the
        # block cap removes common ones. Catches house-number noise.
        rows, toks = _tokens(_col(table, "address_norm"), 4,
                             ADDRESS_STOPWORDS, True)
        keys = _join(_take(country, rows), _take(state, rows), toks)
        return rows, keys
    elif strategy == "address_token":
        # Same without state: survives Andhra Pradesh / Telangana disagreement.
        rows, toks = _tokens(_col(table, "address_norm"), 4,
                             ADDRESS_STOPWORDS, True)
        keys = _join(_take(country, rows), toks)
        return rows, keys
    else:
        raise ValueError(f"unknown blocking strategy: {strategy}")
    return all_rows, keys


def block_keys(table: pa.Table, strategy: str,
               query: bool = False) -> tuple[np.ndarray, pa.Array]:
    """Blocking keys for `strategy`: (row index into `table`, key string).

    Rows with a missing component get no key; token strategies give a row
    one key per surviving token. Duplicate (row, key) pairs are harmless.
    With `query=True` (the Source 1 side), state strategies also emit the
    wildcard-state key so they reach address-less targets.
    """
    state = _col(table, "state")
    if strategy not in STATE_STRATEGIES:
        return _keys(table, strategy, state)
    star = pa.scalar("*", pa.large_string())
    rows, keys = _keys(table, strategy, pc.fill_null(state, star))
    if query:
        wild = pa.array(["*"] * len(table), pa.large_string())
        wrows, wkeys = _keys(table, strategy, wild)
        rows = np.concatenate([rows, wrows])
        keys = pa.concat_arrays([keys, wkeys])
    return rows, keys


STRATEGIES = ("name_exact", "core_state", "glued_state", "variants_state",
              "name_token_state", "name_prefix_state", "name_token_city",
              "house_street", "house_city", "address_token_state",
              "address_token")

# Frozen after the 50k-entity measurements. The three strategies after
# house_street add almost no true pairs and many candidates.
SUBMITTED_STRATEGIES = STRATEGIES[:STRATEGIES.index("house_street") + 1]
SUBMITTED_MAX_BLOCK = 50
SUBMITTED_TOP_K = 50


def join_blocks(query_rows: np.ndarray, query_keys: pa.Array,
                target_rows: np.ndarray, target_keys: pa.Array,
                max_block: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Candidate pairs (query_row, target_row) sharing a key.

    Blocks with more than `max_block` target records are dropped entirely:
    they are too unspecific to be worth scoring. Returns the unique pairs
    and the target-side size of every block the queries touched.
    """
    qn = len(query_keys)
    encoded = pc.dictionary_encode(pa.concat_arrays([query_keys, target_keys]))
    codes = pc.fill_null(encoded.indices, -1).to_numpy()  # -1 = missing key
    q_ok, t_ok = codes[:qn] >= 0, codes[qn:] >= 0
    q = pd.DataFrame({"q": query_rows[q_ok], "k": codes[:qn][q_ok]})
    t = pd.DataFrame({"t": target_rows[t_ok], "k": codes[qn:][t_ok]})
    t = t[t["k"].isin(q["k"].unique())].drop_duplicates()
    sizes = t["k"].value_counts()
    if max_block is not None:
        t = t[t["k"].map(sizes) <= max_block]
    pairs = q.drop_duplicates().merge(t, on="k")[["q", "t"]].drop_duplicates()
    return pairs, sizes.to_numpy()


def build_block_key(record: dict, strategy: str) -> str | None:
    """Blocking key for a single record (debugging aid; see `block_keys`)."""
    table = pa.Table.from_pylist([record])
    rows, keys = block_keys(table, strategy)
    return keys[0].as_py() if len(keys) else None


def build_blocks(records, strategy: str) -> dict[str, list[str]]:
    """Map block key -> list of entity_ids sharing that key."""
    table = records if isinstance(records, pa.Table) else pa.Table.from_pandas(records)
    rows, keys = block_keys(table, strategy)
    ids = table["entity_id"].to_numpy()
    blocks: dict[str, list[str]] = {}
    for r, k in zip(rows, keys.to_pylist()):
        if k is not None:
            blocks.setdefault(k, []).append(ids[r])
    return blocks
