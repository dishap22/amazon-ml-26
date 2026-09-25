"""Compare blocking strategies on a fixed train development subset.

Queries are a seeded sample of Source 1 entities; targets are ALL Source 2/3
records, so block sizes are the real ones. For each strategy alone, and for
the running union in the order given, reports:

  recall      true pairs kept / true pairs          (the recall ceiling)
  oracle_f05  macro F0.5 if the matcher kept exactly the true candidates
  cand/ent    candidates per Source 1 entity: mean, p50, p99, max
  pq          pair quality = true pairs kept / candidate pairs
  rr          reduction ratio vs. the full S1 x (S2+S3) cross product

Needs the preprocessed cache (python scripts/preprocess.py --split train).

Usage:
    python scripts/blocking_experiments.py --sample 50000 --max-block 200
    python scripts/blocking_experiments.py --strategies name_exact house_street --show-misses 20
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

from business_entity_resolution.blocking.exact_blocking import (  # noqa: E402
    STRATEGIES, block_keys, join_blocks,
)

COLUMNS = ["entity_id", "country", "business_name", "business_address",
           "name_norm", "name_core", "name_glued", "name_variants", "state",
           "house_number", "city", "address_norm"]
SHIFT = np.int64(1 << 24)  # target row < 2**24 (10.3M), so q*SHIFT+t is unique


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", default="data/cache/train", type=Path)
    p.add_argument("--sample", default=50_000, type=int)
    p.add_argument("--seed", default=2026, type=int)
    p.add_argument("--max-block", default=200, type=int,
                   help="drop blocks with more target records than this")
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    p.add_argument("--topk", nargs="*", type=int, default=[],
                   help="also report the union pruned to the top K per entity "
                        "by a cheap similarity score, for each K")
    p.add_argument("--show-misses", default=0, type=int,
                   help="print this many true pairs the union misses")
    return p.parse_args()


def load(args):
    s1 = pq.read_table(args.cache_dir / "preprocessed_source1.parquet", columns=COLUMNS)
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(len(s1), size=min(args.sample, len(s1)), replace=False))
    queries = s1.take(pa.array(pick))
    total_s1 = len(s1)
    del s1
    targets = pa.concat_tables(
        pq.read_table(args.cache_dir / f"preprocessed_source{i}.parquet", columns=COLUMNS)
        for i in (2, 3)).combine_chunks()

    gt = pq.read_table(args.cache_dir / "train_ground_truth.parquet")
    gt = gt.filter(pc.is_in(gt["source1_entity_id"], queries["entity_id"])).to_pandas()
    gt = gt.assign(t=gt["matched_entity_ids"].str.split(",")).explode("t")
    gt = gt[gt["t"].notna() & (gt["t"] != "")]
    q_index = pd.Index(queries["entity_id"].to_pandas())
    t_index = pd.Index(targets["entity_id"].to_pandas())
    gq = q_index.get_indexer(gt["source1_entity_id"])
    gtt = t_index.get_indexer(gt["t"])
    assert (gq >= 0).all() and (gtt >= 0).all(), "ground truth ids not found"
    return queries, targets, gq.astype(np.int64), gtt.astype(np.int64), total_s1


def evaluate(cand: np.ndarray, gt_codes: np.ndarray, gq: np.ndarray, n: int,
             n_targets: int, mask: np.ndarray | None = None) -> dict:
    """Metrics for candidate pair codes; `mask` restricts to some queries."""
    cq = cand // SHIFT
    hit = np.isin(gt_codes, cand)
    actual = np.bincount(gq, minlength=n)
    hits = np.bincount(gq[hit], minlength=n)
    per_ent = np.bincount(cq, minlength=n)
    r = np.divide(hits, actual, out=np.zeros(n), where=actual > 0)
    f = np.where(actual == 0, 1.0,
                 np.divide(1.25 * r, 0.25 + r, out=np.zeros(n), where=hits > 0))
    if mask is None:
        mask = np.ones(n, bool)
    sel_gt = mask[gq]
    ncand = per_ent[mask].sum()
    return {
        "recall": hit[sel_gt].mean() if sel_gt.any() else float("nan"),
        "oracle_f05": f[mask].mean(),
        "mean": per_ent[mask].mean(),
        "p50": np.percentile(per_ent[mask], 50),
        "p99": np.percentile(per_ent[mask], 99),
        "max": per_ent[mask].max(),
        "pq": hit[sel_gt].sum() / max(ncand, 1),
        "rr": 1 - ncand / (mask.sum() * n_targets),
    }


def prune_report(ks, union, per_pass, queries, targets, gt_codes, gq, n,
                 n_targets) -> None:
    """Rank each entity's union candidates by a cheap score; keep the top K.

    Scores compared:
      votes      how many blocking passes produced the pair (meta-blocking)
      name       rapidfuzz token_set_ratio on name_norm
      name+addr  name + token_set_ratio on address_norm + 20 * votes
    """
    from rapidfuzz import fuzz, process

    votes = np.unique(np.concatenate(per_pass), return_counts=True)[1]
    q, t = union // SHIFT, union % SHIFT

    def sim(col):
        a = queries[col].combine_chunks().fill_null("").take(pa.array(q)).to_pylist()
        b = targets[col].combine_chunks().fill_null("").take(pa.array(t)).to_pylist()
        return process.cpdist(a, b, scorer=fuzz.token_set_ratio, workers=-1)

    t1 = time.perf_counter()
    name, addr = sim("name_norm"), sim("address_norm")
    print(f"\nPruning the union to top K per entity "
          f"[scored {len(union):,} pairs in {time.perf_counter() - t1:.0f}s]\n"
          + HEADER)
    for label, score in (("votes", votes.astype(float)),
                         ("name", name.astype(float)),
                         ("name+addr", name + addr + 20.0 * votes)):
        order = np.lexsort((-score, q))  # by entity, best score first
        rank = np.empty(len(q), np.int64)
        starts = np.r_[0, np.flatnonzero(np.diff(q[order])) + 1]
        rank[order] = np.arange(len(q)) - np.repeat(starts, np.diff(np.r_[starts, len(q)]))
        for k in ks:
            kept = union[rank < k]
            print(fmt_row(f"top{k} by {label}",
                          evaluate(kept, gt_codes, gq, n, n_targets)))


def fmt_row(label: str, m: dict, extra: str = "") -> str:
    return (f"{label:<26} {m['recall']:7.4f} {m['oracle_f05']:7.4f} "
            f"{m['mean']:8.1f} {m['p50']:5.0f} {m['p99']:6.0f} {m['max']:6.0f} "
            f"{m['pq']:7.4f} {m['rr']:.7f}{extra}")


HEADER = (f"{'strategy':<26} {'recall':>7} {'oracF05':>7} {'cand/ent':>8} "
          f"{'p50':>5} {'p99':>6} {'max':>6} {'pq':>7} {'rr':>9}")


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    queries, targets, gq, gtt, total_s1 = load(args)
    n, n_targets = len(queries), len(targets)
    gt_codes = gq * SHIFT + gtt
    countries = queries["country"].to_numpy(zero_copy_only=False)
    print(f"{n:,} query S1 entities (of {total_s1:,}), {n_targets:,} targets, "
          f"{len(gt_codes):,} true pairs, max block {args.max_block}  "
          f"[loaded in {time.perf_counter() - t0:.0f}s]\n")

    union = np.empty(0, np.int64)
    alone, running, per_pass = [], [], []
    for strategy in args.strategies:
        t1 = time.perf_counter()
        qr, qk = block_keys(queries, strategy, query=True)
        tr, tk = block_keys(targets, strategy)
        pairs, sizes = join_blocks(qr, qk, tr, tk, args.max_block)
        codes = pairs["q"].to_numpy(np.int64) * SHIFT + pairs["t"].to_numpy(np.int64)
        union = np.union1d(union, codes)
        per_pass.append(codes)
        dropped = (sizes > args.max_block).sum() if args.max_block else 0
        alone.append((strategy, evaluate(codes, gt_codes, gq, n, n_targets),
                      f"  blocks>cap {dropped:,}/{len(sizes):,}  "
                      f"{time.perf_counter() - t1:.0f}s"))
        running.append(("+ " + strategy, evaluate(union, gt_codes, gq, n, n_targets)))
        print(fmt_row(strategy, alone[-1][1], alone[-1][2]), flush=True)

    print("\nEach strategy alone\n" + HEADER)
    for label, m, extra in alone:
        print(fmt_row(label, m, extra))
    print("\nCumulative union (in the order given)\n" + HEADER)
    for label, m in running:
        print(fmt_row(label, m))
    print("\nFinal union by country\n" + HEADER)
    for c in sorted(set(countries)):
        print(fmt_row(c, evaluate(union, gt_codes, gq, n, n_targets, countries == c)))
    est = evaluate(union, gt_codes, gq, n, n_targets)["mean"] * total_s1
    print(f"\nProjected candidate pairs on full train S1: {est / 1e6:,.1f}M")

    if args.topk:
        prune_report(args.topk, union, per_pass, queries, targets,
                     gt_codes, gq, n, n_targets)

    if args.show_misses:
        missed = ~np.isin(gt_codes, union)
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(np.flatnonzero(missed),
                         size=min(args.show_misses, missed.sum()), replace=False)
        cols = ["entity_id", "business_name", "business_address"]
        qd = queries.select(cols).take(pa.array(gq[idx])).to_pylist()
        td = targets.select(cols).take(pa.array(gtt[idx])).to_pylist()
        print(f"\n{missed.sum():,} true pairs missed; sample:")
        for a, b in zip(qd, td):
            print(f"  {a['business_name']!r:45} | {a['business_address']}")
            print(f"  {b['business_name']!r:45} | {b['business_address']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
