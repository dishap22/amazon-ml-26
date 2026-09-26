"""Exact blocking: group records by an exactly-matching key.

Keys are built from the preprocessed columns (see docs/preprocessing.md) and
are vectorised with pyarrow to run over the 10M-row Source 2/3 tables. A
strategy may emit several keys per record (token blocking); a record with a
missing component emits no key for it.

Every key starts with the country, so records from different countries never
share a block, and an unseen country (France in test) gets its own blocks
instead of being dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

# Address tokens with no locating power: street types, directionals, unit
# words. Numbers are excluded separately.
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
            alpha_only: bool, digit_min_len: int = 2) -> tuple[np.ndarray, pa.Array]:
    """Explode a string column into (row index, token), filtered.

    `alpha_only` drops every token containing a digit. When off, those tokens
    use `digit_min_len` instead of `min_len`: "sector 22", "plot 74" locate
    well, and the word-length floor would throw them away.
    """
    lists = pc.split_pattern(arr, " ")
    rows = pc.list_parent_indices(lists)
    toks = pc.list_flatten(lists)
    lengths = pc.utf8_length(toks)
    has_digit = pc.match_substring_regex(toks, r"\d")
    keep_word = pc.and_(pc.greater_equal(lengths, min_len), pc.invert(has_digit))
    if alpha_only:
        keep = keep_word
    else:
        keep = pc.or_(keep_word, pc.and_(has_digit,
                                         pc.greater_equal(lengths, digit_min_len)))
    keep = pc.and_(keep, pc.invert(pc.is_in(toks, pa.array(sorted(stopwords)))))
    keep = pc.fill_null(keep, False)
    return (pc.filter(rows, keep).to_numpy(zero_copy_only=False),
            pc.filter(toks, keep))


def _take(arr: pa.Array, rows: np.ndarray) -> pa.Array:
    return pc.take(arr, pa.array(rows))


# Strategies whose key includes the state. A record with no state (usually no
# address at all) is keyed under state "*", and queries probe "*" as well, so
# an address-less target is not silently unreachable. house_street/house_city
# must stay in this set: reading the raw state column makes `_join` return
# null for an unparseable state, emitting no key at all.
STATE_STRATEGIES = {"core_state", "glued_state", "variants_state",
                    "name_token_state", "name_prefix_state",
                    "address_token_state", "address_token_state_num",
                    "house_street", "house_street_num", "house_city",
                    "phonetic_state"}


def _coarsen(skeleton: pa.Array, latin: bool) -> pa.Array:
    if latin:
        skeleton = pc.replace_substring(skeleton, "ch", "C")
    skeleton = pc.replace_substring_regex(skeleton, r"([bcdfgjklmnpqrstvwxyzC])h", r"\1")
    swaps = (("c", "k"), ("C", "c")) if latin else ()
    for old, new in swaps + (("x", "ks"), ("q", "k"), ("z", "j"), ("w", "v"), ("f", "p")):
        skeleton = pc.replace_substring(skeleton, old, new)
    for letter in "bcdgjklmnprstvy":
        skeleton = pc.replace_substring_regex(skeleton, letter + "{2,}", letter)
    return skeleton


def coarse_skeleton(table: pa.Table) -> pa.Array:
    """`name_phonetic_skeleton` with spellings that differ between scripts merged.

    Latin skeletons keep aspiration and English spellings that Indic ones do
    not: "Sharma" gives `shrm`, शर्मा gives `srm`. Dropping an `h` after a
    consonant and mapping x/ks, q/k, z/j, w/v, f/p makes them agree. A Latin
    lone `c` is usually a k sound (Medical) and becomes `k`, while Latin `ch`
    and an Indic `c` (च) both stay `c`. Empty skeletons (Tamil, Malayalam)
    stay null, so they emit no key.
    """
    skeleton = _col(table, "name_phonetic_skeleton")
    latin = pc.fill_null(pc.equal(_col(table, "name_script"), "latin"), False)
    return pc.if_else(latin, _coarsen(skeleton, True), _coarsen(skeleton, False))


def _keys(table: pa.Table, strategy: str,
          state: pa.Array) -> tuple[np.ndarray, pa.Array]:
    country = _col(table, "country")
    all_rows = np.arange(len(table))

    if strategy == "name_exact":
        keys = _join(country, _col(table, "name_norm"))
    elif strategy == "glued":
        # The only forgiving name key needing no state: covers France, and
        # India pairs that disagree on Andhra Pradesh vs Telangana.
        keys = _join(country, _col(table, "name_glued"))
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
    elif strategy == "phonetic_state":
        # Bridges names written in different scripts (Aditya / आदित्य).
        keys = _join(country, state, coarse_skeleton(table))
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
        # No wildcard city on purpose: without one the key collapses to a bare
        # name token, which name_token_state already covers.
        rows, toks = _tokens(_col(table, "name_core"), 3, NAME_STOPWORDS, False)
        keys = _join(_take(country, rows), _take(_col(table, "city"), rows), toks)
        return rows, keys
    elif strategy == "name_token_house":
        # Name word x house number: selective, and survives both city noise and
        # state disagreement. No wildcard on purpose -- without a house number
        # the key collapses to a bare name token, which name_token_state covers.
        rows, toks = _tokens(_col(table, "name_core"), 3, NAME_STOPWORDS, False)
        keys = _join(_take(country, rows),
                     _take(_col(table, "house_number"), rows), toks)
        return rows, keys
    elif strategy in ("house_street", "house_street_num"):
        # Same house number and a shared street/locality word in a state.
        rows, toks = _tokens(_col(table, "address_norm"), 3, ADDRESS_STOPWORDS,
                             strategy == "house_street")
        keys = _join(_take(country, rows), _take(state, rows),
                     _take(_col(table, "house_number"), rows), toks)
        return rows, keys
    elif strategy == "house_city":
        keys = _join(country, state, _col(table, "city"),
                     _col(table, "house_number"))
    elif strategy in ("address_token_state", "address_token_state_num"):
        # Rare address word (street, colony, landmark) within a state; the
        # block cap removes common ones. Catches house-number noise.
        rows, toks = _tokens(_col(table, "address_norm"), 4, ADDRESS_STOPWORDS,
                             strategy == "address_token_state")
        keys = _join(_take(country, rows), _take(state, rows), toks)
        return rows, keys
    elif strategy == "address_token":
        # Same without the state, so state disagreement cannot hide a pair.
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

    Duplicate (row, key) pairs are harmless. With `query=True` (the Source 1
    side), state strategies also emit the wildcard-state key.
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
              "address_token",
              # Experimental; see their branches in `_keys`.
              "house_street_num", "address_token_state_num",
              "glued", "name_token_house", "phonetic_state")

# All 16, re-measured on 2026-09-26 (docs/blocking.md). Strategies that add
# almost no new pairs still add blocking votes, which keep true pairs above
# the top-K cut. Spelled out rather than taken from STRATEGIES, so a new
# experimental strategy cannot change what gets submitted.
SUBMITTED_STRATEGIES = ("name_exact", "core_state", "glued_state",
                        "variants_state", "name_token_state",
                        "name_prefix_state", "name_token_city", "house_street",
                        "house_city", "address_token_state", "address_token",
                        "house_street_num", "address_token_state_num",
                        "glued", "name_token_house", "phonetic_state")
SUBMITTED_MAX_BLOCK = 50
# Locked on 2026-09-26: with the skeleton ranking, the matcher's holdout
# macro F0.5 was 0.924 at top 20 against 0.925 at top 50 (docs/matching.md),
# at 19.6 against 45.3 candidates per entity.
SUBMITTED_TOP_K = 20


def join_blocks(query_rows: np.ndarray, query_keys: pa.Array,
                target_rows: np.ndarray, target_keys: pa.Array,
                max_block: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Candidate pairs (query_row, target_row) sharing a key.

    Blocks with more than `max_block` target records are dropped entirely: too
    unspecific to score. Returns the unique pairs and the target-side size of
    every block the queries touched.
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
