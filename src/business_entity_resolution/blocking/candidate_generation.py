"""Candidate generation — unions the blocking strategies into one candidate set.

The output of this stage is exactly what `output/candidate_pairs.tsv` records:
the final candidate list the matching model runs inference over, not an
earlier pass that gets filtered later.

The submitted recipe is the cap-50 union through ``house_street``, then the
top 50 candidates per Source 1 entity by name similarity, address similarity,
and how many passes found the pair.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow as pa

from .exact_blocking import (
    SUBMITTED_MAX_BLOCK,
    SUBMITTED_STRATEGIES,
    SUBMITTED_TOP_K,
    block_keys,
    join_blocks,
)


def _table(records) -> pa.Table:
    if isinstance(records, pa.Table):
        return records
    return pa.Table.from_pandas(records, preserve_index=False)


def _union(queries: pa.Table, targets: pa.Table, strategies, max_block: int):
    """Return pair rows, target rows, and how many strategies found each pair."""
    parts = []
    for strategy in strategies:
        query_rows, query_keys = block_keys(queries, strategy, query=True)
        target_rows, target_keys = block_keys(targets, strategy)
        pairs, _ = join_blocks(query_rows, query_keys, target_rows, target_keys, max_block)
        if len(pairs):
            parts.append(pairs.assign(strategy=strategy))
    if not parts:
        empty = np.empty(0, np.int64)
        return empty, empty, empty
    import pandas as pd
    stacked = pd.concat(parts, ignore_index=True)
    votes = stacked.groupby(["q", "t"], sort=False)["strategy"].nunique()
    return (
        votes.index.get_level_values("q").to_numpy(np.int64),
        votes.index.get_level_values("t").to_numpy(np.int64),
        votes.to_numpy(np.int64),
    )


def _score(queries, targets, query_rows, target_rows, votes) -> np.ndarray:
    from rapidfuzz import fuzz, process

    def values(table, column, rows):
        array = table[column].combine_chunks().fill_null("")
        return array.take(pa.array(rows)).to_pylist()

    name = process.cpdist(
        values(queries, "name_norm", query_rows),
        values(targets, "name_norm", target_rows),
        scorer=fuzz.token_set_ratio, workers=-1,
    )
    address = process.cpdist(
        values(queries, "address_norm", query_rows),
        values(targets, "address_norm", target_rows),
        scorer=fuzz.token_set_ratio, workers=-1,
    )
    return np.asarray(name) + np.asarray(address) + 20.0 * votes


def generate_candidates(
    source1_records,
    source2_records,
    source3_records,
    *,
    strategies=SUBMITTED_STRATEGIES,
    max_block: int = SUBMITTED_MAX_BLOCK,
    top_k: int = SUBMITTED_TOP_K,
) -> dict[str, list[str]]:
    """Return the ranked final candidate IDs for every Source 1 entity.

    The list is shortest-first in rank order and contains at most ``top_k``
    IDs. Source 1 entities with no surviving candidate map to an empty list.
    """
    queries = _table(source1_records)
    targets = pa.concat_tables([
        _table(source2_records), _table(source3_records),
    ]).combine_chunks()
    query_rows, target_rows, votes = _union(queries, targets, strategies, max_block)
    source_ids = queries["entity_id"].to_pylist()
    ranked = {entity_id: [] for entity_id in source_ids}
    if len(query_rows) == 0:
        return ranked
    score = _score(queries, targets, query_rows, target_rows, votes)
    target_ids = targets["entity_id"].to_pylist()
    order = np.lexsort((-score, query_rows))
    kept = 0
    previous = None
    for index in order:
        query = int(query_rows[index])
        if query != previous:
            kept = 0
            previous = query
        if kept >= top_k:
            continue
        ranked[source_ids[query]].append(target_ids[int(target_rows[index])])
        kept += 1
    return ranked


def write_candidate_pairs(pairs, path) -> None:
    """Write candidate_pairs.tsv — one row per Source 1 entity, comma-joined IDs.

    Every Source 1 entity needs a row, including those with no candidates.
    Rank order from ``generate_candidates`` is preserved. Duplicate IDs in one
    list are written once.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("source1_entity_id\tcandidate_entity_ids\n")
        for source_id, candidates in pairs.items():
            seen: list[str] = []
            seen_ids: set[str] = set()
            for candidate in candidates:
                if candidate not in seen_ids:
                    seen.append(candidate)
                    seen_ids.add(candidate)
            handle.write(f"{source_id}\t{','.join(seen)}\n")
    os.replace(temporary, path)


def recall_ceiling(pairs, ground_truth) -> float:
    """Fraction of true matches present in the candidate set. Diagnostic only."""
    true_pairs = covered = 0
    for source_id, actual in ground_truth.items():
        chosen = set(pairs.get(source_id, ()))
        true_pairs += len(actual)
        covered += len(chosen & set(actual))
    return covered / max(true_pairs, 1)
