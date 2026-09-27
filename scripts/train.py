"""Train the matcher and report holdout macro F0.5.

Each batch of Source 1 entities is blocked, featurised, and written to a
parquet chunk. XGBoost then reads the training rows from those files. Token
weights use the training entities' names only. The threshold is chosen on the
held-out entities. Test files are not read.

Usage:
    python scripts/train.py --sample 0 --chunk-size 20000 --seed 42
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from business_entity_resolution.blocking.candidate_generation import (  # noqa: E402
    build_target_index, generate_ranked_candidates,
)
from business_entity_resolution.blocking.exact_blocking import (  # noqa: E402
    SUBMITTED_TOP_K,
)
from business_entity_resolution.evaluation.evaluate import (  # noqa: E402
    candidate_report, error_breakdown, format_report, macro_fbeta, macro_fbeta_by_group,
)
from business_entity_resolution.features import (  # noqa: E402
    BASELINE_COLUMNS, FEATURE_COLUMNS, build_features, build_labels, fit_token_weights,
)
from business_entity_resolution.models.matcher import (  # noqa: E402
    cross_fit_decisions, decisions_at_threshold, tune_threshold,
)
from business_entity_resolution.models.train import (  # noqa: E402
    fit_from_chunks, train_validation_split,
)
from business_entity_resolution.progress import log  # noqa: E402

READ_COLUMNS = [
    "entity_id", "country", "name_norm", "name_core", "name_glued", "name_variants",
    "legal_suffix", "name_phonetic_skeleton", "name_script", "address_norm", "house_number", "city",
    "state", "postal_code", "address_missing",
]
FEATURE_FIELDS = [
    "entity_id", "country", "name_norm", "name_core", "legal_suffix",
    "name_phonetic_skeleton", "name_script", "address_norm", "house_number", "city", "state",
    "postal_code", "address_missing",
]

# A chunk file is only reused across a rerun if it is newer than every one of
# these. Anything newer here means the chunk is stale
# and must be rebuilt, even if the file happens to still be on disk.
CHUNK_WATCH_FILES = [
    REPO_ROOT / "src/business_entity_resolution/blocking/candidate_generation.py",
    REPO_ROOT / "src/business_entity_resolution/blocking/exact_blocking.py",
    REPO_ROOT / "src/business_entity_resolution/blocking/fuzzy_blocking.py",
    REPO_ROOT / "src/business_entity_resolution/features/feature_builder.py",
    REPO_ROOT / "src/business_entity_resolution/features/name_features.py",
    REPO_ROOT / "src/business_entity_resolution/features/address_features.py",
    Path(__file__).resolve(),
]

# Manifest keys: everything that changes which entities land in which chunk,
# or what a chunk contains. n_estimators/device only affect the later fit, so
# changing those must not force every chunk to be rebuilt.
MANIFEST_KEYS = ("sample", "val_fraction", "seed", "chunk_size", "compare")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/cache/train", type=Path)
    parser.add_argument("--model-out", default="artifacts/matcher.pkl", type=Path)
    parser.add_argument("--sample", default=20_000, type=int,
                        help="Source 1 entities to train on. 0 means all of them.")
    parser.add_argument("--val-fraction", default=0.2, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--n-estimators", default=300, type=int)
    parser.add_argument("--device", default="cpu",
                        help='xgboost device, e.g. "cpu" or "cuda"')
    parser.add_argument("--chunk-size", default=20_000, type=int,
                        help="Source 1 entities per feature parquet.")
    parser.add_argument("--chunk-dir", default="data/cache/train/feature_chunks", type=Path)
    parser.add_argument("--force-chunks", action="store_true",
                        help="rebuild every feature chunk even if a fresh one exists")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="On this sample, score top 20, 30 and 50, then each added feature.",
    )
    return parser.parse_args()


def load_tables(args):
    source1 = pq.read_table(args.cache_dir / "preprocessed_source1.parquet", columns=READ_COLUMNS)
    if args.sample and args.sample < len(source1):
        pick = np.sort(np.random.default_rng(args.seed).choice(
            len(source1), size=args.sample, replace=False,
        ))
        source1 = source1.take(pa.array(pick))
    log(f"source 1: {len(source1):,} rows")
    source2 = pq.read_table(args.cache_dir / "preprocessed_source2.parquet", columns=READ_COLUMNS)
    log(f"source 2: {len(source2):,} rows")
    source3 = pq.read_table(args.cache_dir / "preprocessed_source3.parquet", columns=READ_COLUMNS)
    log(f"source 3: {len(source3):,} rows")
    truth = pq.read_table(args.cache_dir / "train_ground_truth.parquet")
    log(f"ground truth: {len(truth):,} rows")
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


def write_chunk(path, queries, truth_table, weights, val_ids, target_index,
                top_k: int = SUBMITTED_TOP_K) -> dict[str, set[str]]:
    entity_ids = queries["entity_id"].to_pylist()
    ground_truth = truth_for(truth_table, entity_ids)
    ranked = generate_ranked_candidates(queries, None, None, target_index=target_index,
                                        top_k=top_k)
    candidates = {
        entity_id: [candidate_id for candidate_id, _vote in rows]
        for entity_id, rows in ranked.items()
    }
    pairs = []
    votes = []
    ranks = []
    for entity_id, rows in ranked.items():
        for rank, (candidate_id, vote) in enumerate(rows, start=1):
            if vote < 1:
                raise ValueError(f"{entity_id} {candidate_id} has {vote} blocking votes")
            pairs.append((entity_id, candidate_id))
            votes.append(vote)
            ranks.append(rank)
    if pairs:
        features = build_features(
            pairs, lookup_for(queries, target_index.table, candidates), weights, votes=votes,
        )
        features[FEATURE_COLUMNS] = features[FEATURE_COLUMNS].astype("float32")
        features["source1_entity_id"] = [source_id for source_id, _ in pairs]
        features["candidate_entity_id"] = [candidate_id for _, candidate_id in pairs]
        features["candidate_rank"] = ranks
        features["label"] = build_labels(pairs, ground_truth).astype("float32")
        features["is_val"] = [source_id in val_ids for source_id, _ in pairs]
        path.parent.mkdir(parents=True, exist_ok=True)
        features.to_parquet(path, index=False)
    return {entity_id: ground_truth[entity_id] for entity_id in entity_ids if entity_id in val_ids}


def held_out_rows(paths) -> pd.DataFrame:
    parts = []
    for path in paths:
        frame = pd.read_parquet(path)
        held_out = frame[frame["is_val"].astype(bool)]
        if not held_out.empty:
            parts.append(held_out)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def score_slice(matcher, held, truth, countries, seed, k=None) -> dict:
    """Cross-fit macro F0.5 on held-out entities, optionally keeping rank <= k."""
    frame = held if k is None else held[held["candidate_rank"] <= k]
    if frame.empty:
        probabilities = np.empty(0)
        groups: list[str] = []
        candidate_ids: list[str] = []
    else:
        probabilities = matcher.predict_proba(frame)
        groups = frame["source1_entity_id"].tolist()
        candidate_ids = frame["candidate_entity_id"].tolist()
    predicted, thresholds = cross_fit_decisions(
        probabilities, groups, candidate_ids, truth, seed,
    )
    tuned = tune_threshold(probabilities, groups, candidate_ids, truth)
    lists: dict[str, set[str]] = {}
    for entity_id, candidate_id in zip(groups, candidate_ids):
        lists.setdefault(entity_id, set()).add(candidate_id)
    ceiling = candidate_report(lists, truth)
    return {
        "k": 50 if k is None else k,
        "score": macro_fbeta(predicted, truth),
        "in_sample": macro_fbeta(
            decisions_at_threshold(probabilities, groups, candidate_ids, tuned), truth,
        ),
        "thresholds": thresholds,
        "tuned": tuned,
        "by_country": macro_fbeta_by_group(predicted, truth, countries),
        "breakdown": error_breakdown(predicted, truth),
        "oracle": ceiling["oracle_fbeta"],
        "recall_ceiling": ceiling["recall_ceiling"],
        "candidates_per_entity": ceiling["candidate_pairs"] / len(truth),
    }


def format_slice(name: str, result: dict) -> str:
    country = " ".join(
        f"{label} {score:.4f}" for label, score in result["by_country"].items()
    )
    breakdown = result["breakdown"]
    return (
        f"{name}  K={result['k']}  holdout {result['score']:.4f}  "
        f"in-sample {result['in_sample']:.4f}  oracle {result['oracle']:.4f}  "
        f"recall ceiling {result['recall_ceiling']:.4f}  "
        f"cand/ent {result['candidates_per_entity']:.2f}  "
        f"pair P {breakdown['pair_precision']:.4f}  pair R {breakdown['pair_recall']:.4f}  "
        f"thresholds {result['thresholds'][0]:.4f}/{result['thresholds'][1]:.4f}  {country}"
    )


def compare_models(paths, held, truth, countries, weights, args) -> int:
    """One fit per feature set. List length is scored on the baseline and the full set."""
    previous_four = [
        *BASELINE_COLUMNS,
        "name_token_set", "addr_house_similar", "blocking_votes", "name_phonetic",
    ]
    specs = [
        ("baseline", list(BASELINE_COLUMNS), (20, 30, 50)),
        ("plus name_token_set", [*BASELINE_COLUMNS, "name_token_set"], (50,)),
        ("plus addr_house_similar", [*BASELINE_COLUMNS, "addr_house_similar"], (50,)),
        ("plus blocking_votes", [*BASELINE_COLUMNS, "blocking_votes"], (50,)),
        ("plus name_phonetic", [*BASELINE_COLUMNS, "name_phonetic"], (50,)),
        ("plus addr_token_set", [*BASELINE_COLUMNS, "addr_token_set"], (50,)),
        ("plus name_script_differs", [*BASELINE_COLUMNS, "name_script_differs"], (50,)),
        ("previous four", previous_four, (50,)),
        ("all six", list(FEATURE_COLUMNS), (20, 30, 50)),
    ]
    lines = []
    rows = []
    out_dir = args.model_out.parent / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {"n_estimators": args.n_estimators, "seed": args.seed,
              "token_weights": weights, "device": args.device}
    for name, columns, cutoffs in specs:
        print(f"fitting {name}", flush=True)
        matcher = fit_from_chunks(paths, config, columns=columns,
                                  checkpoint_dir=args.model_out.parent / "checkpoints")
        for cutoff in cutoffs:
            result = score_slice(matcher, held, truth, countries, args.seed, cutoff)
            if cutoff == cutoffs[-1]:
                matcher.threshold = result["tuned"]
            line = format_slice(name, result)
            print(line, flush=True)
            lines.append(line)
            breakdown = result["breakdown"]
            rows.append({
                "name": name,
                "k": int(result["k"]),
                "holdout": result["score"],
                "in_sample": result["in_sample"],
                "oracle": result["oracle"],
                "recall_ceiling": result["recall_ceiling"],
                "candidates_per_entity": result["candidates_per_entity"],
                "pair_precision": breakdown["pair_precision"],
                "pair_recall": breakdown["pair_recall"],
                "india": result["by_country"].get("India"),
                "us": result["by_country"].get("US"),
                "thresholds": result["thresholds"],
                "score_lost_partial": breakdown.get("score_lost_partial_overlap"),
                "score_lost_empty": breakdown.get("score_lost_predicted_empty"),
                "score_lost_singleton": breakdown.get("score_lost_singleton_false_merge"),
            })
        safe = name.replace(" ", "_")
        matcher.save(out_dir / f"{safe}.pkl")
    report = args.model_out.with_name("holdout_compare.txt")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {"sample": args.sample, "seed": args.seed, "rows": rows}
    json_path = args.model_out.with_name("holdout_compare.json")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {report}")
    print(f"wrote {json_path}")
    return 0


def _manifest_matches(chunk_dir: Path, args: argparse.Namespace) -> bool:
    """True if a previous run's chunks were built from the same split/config."""
    manifest_path = chunk_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        saved = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    current = {key: getattr(args, key) for key in MANIFEST_KEYS}
    current = {key: (str(value) if isinstance(value, Path) else value)
              for key, value in current.items()}
    return saved == current


def _write_manifest(chunk_dir: Path, args: argparse.Namespace) -> None:
    manifest = {key: getattr(args, key) for key in MANIFEST_KEYS}
    manifest = {key: (str(value) if isinstance(value, Path) else value)
               for key, value in manifest.items()}
    (chunk_dir / "manifest.json").write_text(json.dumps(manifest))


def _newest_watched_mtime(args: argparse.Namespace) -> float:
    """mtime of the freshest input that could change a chunk's contents."""
    watched = [
        args.cache_dir / "preprocessed_source1.parquet",
        args.cache_dir / "preprocessed_source2.parquet",
        args.cache_dir / "preprocessed_source3.parquet",
        args.cache_dir / "train_ground_truth.parquet",
        *CHUNK_WATCH_FILES,
    ]
    return max(path.stat().st_mtime for path in watched if path.exists())


def _chunk_is_fresh(path: Path, newest_watched: float) -> bool:
    return path.exists() and path.stat().st_mtime >= newest_watched


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    log("loading preprocessed tables")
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
    log(f"split {len(train_ids):,} train / {len(val_ids):,} val entities, "
        f"{len(weights):,} token weights")
    log(f"indexing {len(source2) + len(source3):,} targets")
    target_index = build_target_index(source2, source3)
    del source2, source3
    log("target index built")

    args.chunk_dir.mkdir(parents=True, exist_ok=True)
    resume = not args.force_chunks and _manifest_matches(args.chunk_dir, args)
    if not resume:
        for old in args.chunk_dir.glob("part-*.parquet"):
            old.unlink()
        _write_manifest(args.chunk_dir, args)
    newest_watched = _newest_watched_mtime(args)

    paths = []
    val_truth: dict[str, set[str]] = {}
    reused = built = 0
    starts = range(0, len(source1), args.chunk_size)
    progress = tqdm(starts, desc="chunks", unit="chunk")
    for start in progress:
        queries = source1.slice(start, args.chunk_size)
        path = args.chunk_dir / f"part-{start:07d}.parquet"
        if resume and _chunk_is_fresh(path, newest_watched):
            reused += 1
            chunk_entity_ids = queries["entity_id"].to_pylist()
            ground_truth = truth_for(truth_table, chunk_entity_ids)
            val_truth.update({entity_id: ground_truth[entity_id]
                              for entity_id in chunk_entity_ids if entity_id in val_ids})
            paths.append(path)
            progress.set_postfix(reused=reused, built=built)
            continue
        built += 1
        # --compare scores ranks up to 50, so it needs the top 50. A normal
        # run trains on the submitted list length, like prediction.
        val_truth.update(write_chunk(
            path, queries, truth_table, weights, val_ids, target_index,
            top_k=max(50, SUBMITTED_TOP_K) if args.compare else SUBMITTED_TOP_K,
        ))
        if path.exists():
            paths.append(path)
        progress.set_postfix(reused=reused, built=built)
    log(f"{len(paths)} feature chunks ({reused} reused, {built} rebuilt)")

    # Blocking is done and everything below reads the chunk files. The target
    # index (Source 2+3 plus every strategy's keys) is the largest thing in
    # memory, and `queries` is a slice that keeps all of source1's buffers
    # alive. Arrow keeps freed memory in its own pool, so hand it back too,
    # or the XGBoost matrix cannot reuse it.
    del target_index, source1, truth_table, names, entity_ids
    queries = None
    gc.collect()
    pa.default_memory_pool().release_unused()
    log("released blocking memory")

    if args.compare:
        held = held_out_rows(paths)
        compare_models(paths, held, val_truth, countries, weights, args)
        print(f"compare finished in {time.perf_counter() - started:.0f}s")
        return 0

    log("fitting")
    matcher = fit_from_chunks(
        paths,
        {"n_estimators": args.n_estimators, "seed": args.seed,
         "token_weights": weights, "device": args.device},
        checkpoint_dir=args.model_out.parent / "checkpoints",
    )
    groups: list[str] = []
    candidate_ids: list[str] = []
    probability_parts = []
    for path in tqdm(paths, desc="scoring held-out", unit="chunk"):
        frame = pd.read_parquet(path)
        held_out = frame[frame["is_val"].astype(bool)]
        if held_out.empty:
            continue
        groups.extend(held_out["source1_entity_id"].tolist())
        candidate_ids.extend(held_out["candidate_entity_id"].tolist())
        probability_parts.append(matcher.predict_proba(held_out[FEATURE_COLUMNS]))
        del frame, held_out
    probabilities = np.concatenate(probability_parts) if probability_parts else np.empty(0)
    log(f"scored {len(probabilities):,} held-out pairs for {len(val_truth):,} entities")
    # The saved threshold uses every held-out entity. The reported score
    # decides each half of them at the threshold tuned on the other half.
    matcher.threshold = tune_threshold(probabilities, groups, candidate_ids, val_truth,
                                       desc="tuning threshold")
    in_sample = macro_fbeta(
        decisions_at_threshold(probabilities, groups, candidate_ids, matcher.threshold), val_truth,
    )
    predicted, half_thresholds = cross_fit_decisions(
        probabilities, groups, candidate_ids, val_truth, args.seed, desc="cross-fit",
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
    log(f"saved {args.model_out} in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
