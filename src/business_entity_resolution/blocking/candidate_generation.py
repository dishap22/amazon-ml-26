"""Candidate generation — unions the blocking strategies into one candidate set.

The output of this stage is exactly what `output/candidate_pairs.tsv` records:
the final candidate list the matching model runs inference over, not an
earlier pass that gets filtered later.

The submitted recipe is all 15 blocking strategies, a block cap of 50, then
the top 50 candidates per Source 1 entity by name similarity, address
similarity, and how many passes found the pair.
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


class TargetIndex:
    """Blocking keys for Source 2 and Source 3, built once and reused per chunk."""

    def __init__(self, table: pa.Table, keys: dict):
        self.table = table
        self.keys = keys


def build_target_index(source2_records, source3_records, strategies=SUBMITTED_STRATEGIES) -> TargetIndex:
    """Key every target record once. Query chunks then join against this index."""
    targets = pa.concat_tables([
        _table(source2_records), _table(source3_records),
    ]).combine_chunks()
    return TargetIndex(targets, {
        strategy: block_keys(targets, strategy) for strategy in strategies
    })


def _union(queries: pa.Table, targets: pa.Table, strategies, max_block: int, target_index=None):
    """Return pair rows, target rows, and how many strategies found each pair."""
    parts = []
    for strategy in strategies:
        query_rows, query_keys = block_keys(queries, strategy, query=True)
        if target_index is None:
            target_rows, target_keys = block_keys(targets, strategy)
        else:
            target_rows, target_keys = target_index.keys[strategy]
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


def generate_ranked_candidates(
    source1_records,
    source2_records,
    source3_records,
    *,
    strategies=SUBMITTED_STRATEGIES,
    max_block: int = SUBMITTED_MAX_BLOCK,
    top_k: int = SUBMITTED_TOP_K,
    target_index: TargetIndex | None = None,
) -> dict[str, list[tuple[str, int]]]:
    """Return ranked ``(candidate_id, vote_count)`` pairs for every Source 1 entity.

    Best score first, at most ``top_k`` candidates. The vote count is how
    many strategies found that pair. An entity with nothing left maps to an
    empty list.
    """
    queries = _table(source1_records)
    if target_index is None:
        if source2_records is None or source3_records is None:
            raise ValueError("source2_records and source3_records are required unless target_index is given")
        targets = pa.concat_tables([
            _table(source2_records), _table(source3_records),
        ]).combine_chunks()
    else:
        targets = target_index.table
    query_rows, target_rows, votes = _union(
        queries, targets, strategies, max_block, target_index,
    )
    source_ids = queries["entity_id"].to_pylist()
    ranked: dict[str, list[tuple[str, int]]] = {entity_id: [] for entity_id in source_ids}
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
        ranked[source_ids[query]].append(
            (target_ids[int(target_rows[index])], int(votes[index]))
        )
        kept += 1
    return ranked


def generate_candidates(
    source1_records,
    source2_records,
    source3_records,
    *,
    strategies=SUBMITTED_STRATEGIES,
    max_block: int = SUBMITTED_MAX_BLOCK,
    top_k: int = SUBMITTED_TOP_K,
    target_index: TargetIndex | None = None,
) -> dict[str, list[str]]:
    """Return the ranked final candidate IDs for every Source 1 entity.

    The list is best-score first and contains at most ``top_k`` IDs. Source 1
    entities with no surviving candidate map to an empty list.
    """
    ranked = generate_ranked_candidates(
        source1_records,
        source2_records,
        source3_records,
        strategies=strategies,
        max_block=max_block,
        top_k=top_k,
        target_index=target_index,
    )
    return {
        entity_id: [candidate_id for candidate_id, _votes in rows]
        for entity_id, rows in ranked.items()
    }


def check_id_list(source_id: str, other_ids, *, source1_ids: set[str] | None = None) -> None:
    """Reject a row whose Source 1 key or Source 2/3 ids have the wrong form."""
    if source1_ids is not None and source_id not in source1_ids:
        raise ValueError(f"{source_id} is not a Source 1 id of this split")
    if not str(source_id).startswith("S1-"):
        raise ValueError(f"{source_id} is not a Source 1 id")
    for other_id in other_ids:
        if not (str(other_id).startswith("S2-") or str(other_id).startswith("S3-")):
            raise ValueError(f"{other_id} is not a Source 2 or Source 3 id")


def write_candidate_pairs(pairs, path, *, source1_ids: set[str] | None = None) -> None:
    """Write candidate_pairs.tsv — one row per Source 1 entity, comma-joined IDs.

    Every Source 1 entity needs a row, including those with no candidates.
    Rank order from ``generate_candidates`` is preserved. Duplicate IDs in one
    list are written once.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(source1_ids) if source1_ids is not None else list(pairs.keys())
    allowed = set(source1_ids) if source1_ids is not None else None
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("source1_entity_id\tcandidate_entity_ids\n")
        for source_id in rows:
            candidates = pairs.get(source_id, ())
            check_id_list(source_id, candidates, source1_ids=allowed)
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
