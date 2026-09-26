"""Train the matcher and report holdout macro F0.5.

Each batch of Source 1 entities is blocked, featurised, and written to a
parquet chunk. XGBoost then reads the training rows from those files. Token
weights use the training entities' names only. The threshold is chosen on the
held-out entities. Test files are not read.

Usage:
    python scripts/train.py --sample 0 --chunk-size 20000 --seed 42
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.blocking.candidate_generation import (  # noqa: E402
    build_target_index, generate_candidates,
)
from business_entity_resolution.evaluation.evaluate import (  # noqa: E402
    error_breakdown, format_report, macro_fbeta, macro_fbeta_by_group,
)
from business_entity_resolution.features import (  # noqa: E402
    FEATURE_COLUMNS, build_features, build_labels, fit_token_weights, iter_pairs,
)
from business_entity_resolution.models.matcher import (  # noqa: E402
    cross_fit_decisions, decisions_at_threshold, tune_threshold,
)
from business_entity_resolution.models.train import (  # noqa: E402
    fit_from_chunks, train_validation_split,
)

READ_COLUMNS = [
    "entity_id", "country", "name_norm", "name_core", "name_glued", "name_variants",
    "legal_suffix", "address_norm", "house_number", "city", "state", "postal_code",
    "address_missing", "name_script", "name_phonetic_skeleton",
]
FEATURE_FIELDS = [
    "entity_id", "country", "name_norm", "name_core", "legal_suffix",
    "address_norm", "house_number", "city", "state", "postal_code", "address_missing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/cache/train", type=Path)
    parser.add_argument("--model-out", default="artifacts/matcher.pkl", type=Path)
    parser.add_argument("--sample", default=20_000, type=int,
                        help="Source 1 entities to train on. 0 means all of them.")
    parser.add_argument("--val-fraction", default=0.2, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--n-estimators", default=300, type=int)
    parser.add_argument("--chunk-size", default=20_000, type=int,
                        help="Source 1 entities per feature parquet.")
    parser.add_argument("--chunk-dir", default="data/cache/train/feature_chunks", type=Path)
    return parser.parse_args()


def load_tables(args):
    source1 = pq.read_table(args.cache_dir / "preprocessed_source1.parquet", columns=READ_COLUMNS)
    if args.sample and args.sample < len(source1):
        pick = np.sort(np.random.default_rng(args.seed).choice(
            len(source1), size=args.sample, replace=False,
        ))
        source1 = source1.take(pa.array(pick))
    source2 = pq.read_table(args.cache_dir / "preprocessed_source2.parquet", columns=READ_COLUMNS)
    source3 = pq.read_table(args.cache_dir / "preprocessed_source3.parquet", columns=READ_COLUMNS)
    truth = pq.read_table(args.cache_dir / "train_ground_truth.parquet")
    return source1, source2, source3, truth


def truth_for(truth_table: pa.Table, entity_ids: list[str]) -> dict[str, set[str]]:
    selected = truth_table.filter(pc.is_in(truth_table["source1_entity_id"], pa.array(entity_ids)))
    found = {
        entity_id: set(matched.split(",")) if isinstance(matched, str) and matched else set()
        for entity_id, matched in zip(
            selected["source1_entity_id"].to_pylist(),
            selected["matched_entity_ids"].to_pylist(),
        )
    }
    for entity_id in entity_ids:
        found.setdefault(entity_id, set())
    return found


def lookup_for(queries: pa.Table, targets: pa.Table, candidates: dict[str, list[str]]) -> pd.DataFrame:
    needed_ids = sorted({candidate_id for ids in candidates.values() for candidate_id in ids})
    parts = [queries.select(FEATURE_FIELDS)]
    if needed_ids:
        parts.append(targets.filter(pc.is_in(targets["entity_id"], pa.array(needed_ids))).select(FEATURE_FIELDS))
    return pa.concat_tables(parts).to_pandas().drop_duplicates("entity_id").set_index("entity_id")


def write_chunk(path, queries, truth_table, weights, val_ids, target_index) -> dict[str, set[str]]:
    entity_ids = queries["entity_id"].to_pylist()
    ground_truth = truth_for(truth_table, entity_ids)
    candidates = generate_candidates(queries, None, None, target_index=target_index)
    pairs = list(iter_pairs(candidates))
    if pairs:
        features = build_features(pairs, lookup_for(queries, target_index.table, candidates), weights)
        features[FEATURE_COLUMNS] = features[FEATURE_COLUMNS].astype("float32")
        features["source1_entity_id"] = [source_id for source_id, _ in pairs]
        features["candidate_entity_id"] = [candidate_id for _, candidate_id in pairs]
        features["label"] = build_labels(pairs, ground_truth).astype("float32")
        features["is_val"] = [source_id in val_ids for source_id, _ in pairs]
        path.parent.mkdir(parents=True, exist_ok=True)
        features.to_parquet(path, index=False)
    return {entity_id: ground_truth[entity_id] for entity_id in entity_ids if entity_id in val_ids}


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    print("loading", flush=True)
    source1, source2, source3, truth_table = load_tables(args)
    entity_ids = source1["entity_id"].to_pylist()
    countries = dict(zip(entity_ids, source1["country"].to_pylist()))
    train_ids, val_ids = train_validation_split(entity_ids, args.val_fraction, args.seed)
    val_ids = set(val_ids)
    names = [
        name for name, entity_id in zip(source1["name_norm"].to_pylist(), entity_ids)
        if entity_id not in val_ids and isinstance(name, str)
    ]
    weights = fit_token_weights(names)
    print(f"split {len(train_ids)} train / {len(val_ids)} val entities, {len(weights)} token weights", flush=True)
    print("indexing targets", flush=True)
    target_index = build_target_index(source2, source3)
    del source2, source3

    if args.chunk_dir.exists():
        for old in args.chunk_dir.glob("part-*.parquet"):
            old.unlink()
    args.chunk_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    val_truth: dict[str, set[str]] = {}
    for start in range(0, len(source1), args.chunk_size):
        queries = source1.slice(start, args.chunk_size)
        path = args.chunk_dir / f"part-{start:07d}.parquet"
        print(f"chunk {start}:{start + len(queries)}", flush=True)
        val_truth.update(write_chunk(
            path, queries, truth_table, weights, val_ids, target_index,
        ))
        if path.exists():
            paths.append(path)
    print(f"{len(paths)} feature chunks", flush=True)

    print("fitting", flush=True)
    matcher = fit_from_chunks(
        paths,
        {"n_estimators": args.n_estimators, "seed": args.seed, "token_weights": weights},
    )
    groups: list[str] = []
    candidate_ids: list[str] = []
    probability_parts = []
    for path in paths:
        frame = pd.read_parquet(path)
        held_out = frame[frame["is_val"].astype(bool)]
        if held_out.empty:
            continue
        groups.extend(held_out["source1_entity_id"].tolist())
        candidate_ids.extend(held_out["candidate_entity_id"].tolist())
        probability_parts.append(matcher.predict_proba(held_out[FEATURE_COLUMNS]))
        del frame, held_out
    probabilities = np.concatenate(probability_parts) if probability_parts else np.empty(0)
    # The saved threshold uses every held-out entity. The reported score
    # decides each half of them at the threshold tuned on the other half.
    matcher.threshold = tune_threshold(probabilities, groups, candidate_ids, val_truth)
    in_sample = macro_fbeta(
        decisions_at_threshold(probabilities, groups, candidate_ids, matcher.threshold), val_truth,
    )
    predicted, half_thresholds = cross_fit_decisions(
        probabilities, groups, candidate_ids, val_truth, args.seed,
    )
    score = macro_fbeta(predicted, val_truth)
    by_country = macro_fbeta_by_group(predicted, val_truth, countries)
    print(f"threshold {matcher.threshold:.4f} (halves chose "
          f"{half_thresholds[0]:.4f} and {half_thresholds[1]:.4f})")
    print(f"holdout macro F0.5 {score:.4f} (in-sample {in_sample:.4f}, optimistic)")
    print("by country")
    for country, country_score in by_country.items():
        print(f"  {country}  {country_score:.4f}")
    print(format_report(error_breakdown(predicted, val_truth)))
    matcher.save(args.model_out)
    print(f"saved {args.model_out} in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
