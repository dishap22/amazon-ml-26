"""End-to-end pipeline: load -> normalise -> block -> featurise -> match -> write.

Entry points live in scripts/train.py and scripts/predict.py; this module holds
the shared stages so both paths run identical preprocessing and blocking.
"""

import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

# Arrow-backed strings: one compact buffer per column instead of a Python
# object per cell -- the 10M-row S2/S3 tables don't fit in RAM otherwise.
STR_DTYPE = "string[pyarrow]"
_ARROW_STRINGS = {pa.string(): pd.StringDtype("pyarrow"),
                  pa.large_string(): pd.StringDtype("pyarrow")}


def _cache_path(tsv_path: Path, cache_dir) -> Path:
    cache_dir = Path(cache_dir) if cache_dir else tsv_path.parent.parent / "cache"
    return cache_dir / tsv_path.parent.name / (tsv_path.stem + ".parquet")


def read_tsv(path, cache_dir=None, use_cache: bool = True) -> pd.DataFrame:
    """Read one challenge TSV with every column kept as exact text.

    - sep="\\t": fields contain commas.
    - dtype=str: no numeric guessing, so PIN "011001" keeps its leading zero.
    - keep_default_na=False: "", "null", "NA" stay literal strings instead of
      becoming NaN ("NA" can be a real name; missingness is decided in
      preprocessing, not by pandas).

    The first read is cached as parquet under data/cache/<split>/ and reused
    while it is newer than the TSV.
    """
    path = Path(path)
    cache = _cache_path(path, cache_dir)
    if use_cache and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        # Plain pd.read_parquet hands back string[python]; map Arrow strings
        # explicitly so the cached frame keeps the compact dtype.
        return pq.read_table(cache).to_pandas(types_mapper=_ARROW_STRINGS.get)

    df = pd.read_csv(path, sep="\t", dtype=STR_DTYPE, keep_default_na=False,
                     quoting=3)  # QUOTE_NONE: a stray " must not swallow the tab
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, cache)  # never leave a half-written cache behind
    return df


def load_sources(data_dir, split: str, cache_dir=None):
    """Load source1/2/3 TSVs for `split` ("train" or "test").

    Returns (source1, source2, source3) DataFrames with columns entity_id,
    business_name, business_address, country -- all string[pyarrow].
    """
    data_dir = Path(data_dir)
    return tuple(read_tsv(data_dir / f"{split}_source{i}.tsv", cache_dir)
                 for i in (1, 2, 3))


def load_ground_truth(path, cache_dir=None) -> dict[str, set[str]]:
    """Read train_ground_truth.tsv into {source1_entity_id: {matched ids}}.

    Every Source 1 entity is a key; singletons map to an empty set.
    """
    gt = read_tsv(path, cache_dir)
    return {s1: set(m.split(",")) if m else set()
            for s1, m in zip(gt["source1_entity_id"], gt["matched_entity_ids"])}


def run_pipeline(
    data_dir,
    output_dir,
    split: str = "test",
    matcher=None,
    *,
    model_path=None,
    cache_dir=None,
    chunk_size: int = 20_000,
):
    """Run blocking, features, and the saved matcher; write both output TSVs.

    Uses the preprocessed parquet cache for ``split``. Every Source 1 entity
    gets exactly one row in both files, empty list included. Predicted matches
    are a subset of the candidates.
    """
    from business_entity_resolution.blocking.candidate_generation import (
        build_target_index,
        generate_ranked_candidates,
        write_candidate_pairs,
    )
    from business_entity_resolution.features import build_features
    from business_entity_resolution.models.matcher import Matcher, decisions_at_threshold
    from business_entity_resolution.progress import log

    if matcher is None:
        if model_path is None:
            raise ValueError("run_pipeline needs a matcher or model_path")
        matcher = Matcher.load(model_path)
        log(f"loaded {model_path} (threshold {matcher.threshold:.4f})")
    if matcher.token_weights is None:
        raise ValueError("matcher is missing token_weights; retrain with scripts/train.py")

    cache_dir = Path(cache_dir) if cache_dir else Path(data_dir).parent / "cache" / split
    columns = [
        "entity_id", "country", "name_norm", "name_core", "name_glued", "name_variants",
        "legal_suffix", "name_phonetic_skeleton", "name_script", "address_norm", "house_number", "city",
        "state", "postal_code", "address_missing",
    ]
    log(f"loading preprocessed tables from {cache_dir}")
    source1 = pq.read_table(cache_dir / "preprocessed_source1.parquet", columns=columns)
    source2 = pq.read_table(cache_dir / "preprocessed_source2.parquet", columns=columns)
    source3 = pq.read_table(cache_dir / "preprocessed_source3.parquet", columns=columns)
    log(f"source 1/2/3: {len(source1):,} / {len(source2):,} / {len(source3):,} rows")
    log(f"indexing {len(source2) + len(source3):,} targets")
    target_index = build_target_index(source2, source3)
    del source2, source3
    log("target index built")

    source1_ids = source1["entity_id"].to_pylist()
    output_dir = Path(output_dir)
    candidate_path = output_dir / "candidate_pairs.tsv"
    matching_path = output_dir / "matching_results.tsv"
    candidates: dict[str, list[str]] = {}
    predicted: dict[str, set[str]] = {}
    feature_fields = [
        "entity_id", "country", "name_norm", "name_core", "legal_suffix",
        "name_phonetic_skeleton", "name_script", "address_norm", "house_number", "city", "state",
        "postal_code", "address_missing",
    ]
    model_columns = list(matcher.feature_columns or [])
    starts = range(0, len(source1), chunk_size)
    total_pairs = 0
    progress = tqdm(starts, desc="chunks", unit="chunk")
    for start in progress:
        queries = source1.slice(start, chunk_size)
        ranked = generate_ranked_candidates(queries, None, None, target_index=target_index)
        pairs = []
        votes = []
        found: dict[str, list[str]] = {}
        for entity_id, rows in ranked.items():
            found[entity_id] = []
            for candidate_id, vote in rows:
                found[entity_id].append(candidate_id)
                pairs.append((entity_id, candidate_id))
                votes.append(vote)
        candidates.update(found)
        if pairs:
            needed = pa.array(sorted({candidate_id for _, candidate_id in pairs}))
            lookup = pa.concat_tables([
                queries.select(feature_fields),
                target_index.table.filter(pc.is_in(target_index.table["entity_id"], needed)).select(feature_fields),
            ]).to_pandas().drop_duplicates("entity_id").set_index("entity_id")
            features = build_features(pairs, lookup, matcher.token_weights, votes=votes)
            if model_columns:
                features = features[model_columns]
            predicted.update(decisions_at_threshold(
                matcher.predict_proba(features),
                [source_id for source_id, _ in pairs],
                [candidate_id for _, candidate_id in pairs],
                matcher.threshold,
            ))

        # Checkpoint after every chunk.
        processed_so_far = source1_ids[:start + len(queries)]
        write_candidate_pairs(candidates, candidate_path, source1_ids=processed_so_far)
        write_matching_results(predicted, processed_so_far, matching_path)
        total_pairs += len(pairs)
        progress.set_postfix(pairs=total_pairs, matched=len(predicted))

    log(f"wrote {candidate_path} ({total_pairs:,} pairs) and {matching_path} "
        f"({len(predicted):,} of {len(source1_ids):,} entities matched)")
    return predicted, candidates


def write_matching_results(matches, source1_ids, path) -> None:
    """Write matching_results.tsv, one row per Source 1 entity.

    Line endings are LF. Every Source 1 id is written, with an empty match
    list when the model predicts a singleton.
    """
    from business_entity_resolution.blocking.candidate_generation import check_id_list

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("source1_entity_id\tmatched_entity_ids\n")
        for source_id in source1_ids:
            chosen = list(dict.fromkeys(matches.get(source_id, ())))
            check_id_list(source_id, chosen)
            handle.write(f"{source_id}\t{','.join(chosen)}\n")
    os.replace(temporary, path)
