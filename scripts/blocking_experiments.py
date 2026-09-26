"""Compare blocking strategies on a fixed train development subset.

Queries are a seeded sample of Source 1 entities; targets are ALL Source 2/3
records, so block sizes are the real ones. For each strategy alone, for the
running union in the order given, and for the union with each strategy removed
(leave-one-out), reports:

  recall      true pairs kept / true pairs          (the recall ceiling)
  oracle_f05  macro F0.5 if the matcher kept exactly the true candidates
  cand/ent    candidates per Source 1 entity: mean, p50, p99, max
  pq          pair quality = true pairs kept / candidate pairs
  rr          reduction ratio vs. the full S1 x (S2+S3) cross product

Several --max-block caps can be swept in one run. Blocking keys are built once
per strategy and joined at every cap, so a sweep costs little more than one
cap: building keys over the 10M-row target table is the expensive part.

Needs the preprocessed cache (python scripts/preprocess.py --split train).
Ground truth goes through pipeline.read_tsv, which reuses the parquet cache
under --cache-dir while it is newer than the TSV and writes it if it is not.

Usage:
    python scripts/blocking_experiments.py --sample 50000 --max-block 50 200
    python scripts/blocking_experiments.py --strategies name_exact house_street --show-misses 20
    python scripts/blocking_experiments.py --max-block 50 --topk 10 50 --out artifacts/blocking.csv
"""

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import resource
except ImportError:  # Windows has no `resource`; peak RSS is then unreported.
    resource = None

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.blocking.candidate_generation import (  # noqa: E402
    rank_scores,
)
from business_entity_resolution.blocking.exact_blocking import (  # noqa: E402
    STRATEGIES, block_keys, join_blocks,
)
from business_entity_resolution.pipeline import read_tsv  # noqa: E402

COLUMNS = ["entity_id", "country", "business_name", "business_address",
           "name_norm", "name_core", "name_glued", "name_variants", "state",
           "house_number", "city", "address_norm", "name_script",
           "name_phonetic_skeleton"]
SHIFT = np.int64(1 << 24)  # target row < 2**24, so q*SHIFT+t is unique
METRICS = ["recall", "oracle_f05", "mean", "p50", "p99", "max", "pq", "rr"]
CSV_FIELDS = ["run", "seed", "sample", "max_block", "kind", "label"] + METRICS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", default="data/cache", type=Path,
                   help="cache root, as in scripts/preprocess.py; the "
                        "preprocessed tables live in <root>/<split>")
    p.add_argument("--split", default="train", choices=("train", "test"))
    p.add_argument("--gt", default="data/train/train_ground_truth.tsv", type=Path,
                   help="raw ground-truth TSV")
    p.add_argument("--sample", default=50_000, type=int)
    p.add_argument("--seed", default=2026, type=int)
    p.add_argument("--max-block", nargs="+", default=[200], type=int,
                   help="drop blocks with more target records than this; "
                        "several values are swept in one run")
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    p.add_argument("--topk", nargs="*", type=int, default=[],
                   help="also report the union pruned to the top K per entity "
                        "by a cheap similarity score, for each K")
    p.add_argument("--show-misses", default=0, type=int,
                   help="print this many true pairs the union misses")
    p.add_argument("--composition", action="store_true",
                   help="classify wrong candidates as planted distractors vs "
                        "real records owned by another entity (explodes the "
                        "full ground truth, costs ~1GB)")
    p.add_argument("--out", default=None, type=Path,
                   help="append every reported row to this CSV")
    p.add_argument("--score-chunk", default=1_000_000, type=int,
                   help="pairs scored per batch in --topk (caps memory)")
    return p.parse_args()


def read_preprocessed(args, source: int) -> pa.Table:
    """One preprocessed source table, or the command that builds it."""
    path = args.cache_dir / args.split / f"preprocessed_source{source}.parquet"
    if not path.exists():
        raise SystemExit(
            f"missing {path}\nbuild it with: python scripts/preprocess.py "
            f"--data-dir data/{args.split} --split {args.split} "
            f"--cache-dir {args.cache_dir} --sources {source}")
    return pq.read_table(path, columns=COLUMNS)


def load(args):
    s1 = read_preprocessed(args, 1)
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(len(s1), size=min(args.sample, len(s1)), replace=False))
    queries = s1.take(pa.array(pick))
    total_s1 = len(s1)
    del s1
    targets = pa.concat_tables(
        read_preprocessed(args, i) for i in (2, 3)).combine_chunks()

    # read_tsv, not a private reader: it brings the mtime-guarded parquet cache
    # and the QUOTE_NONE/keep_default_na dialect the raw files need. Nothing
    # here is ever null, so "" is the only empty marker to test for.
    gt = read_tsv(args.gt, args.cache_dir)
    print(f"ground truth: {args.gt}")
    q_index = pd.Index(queries["entity_id"].to_pandas())
    t_index = pd.Index(targets["entity_id"].to_pandas())

    # Which targets are owned by SOME Source 1 entity, not just a sampled one.
    # A wrong candidate outside this set is a planted distractor; inside it,
    # it is a real record belonging to a different entity. Different fixes.
    matched_targets = None
    if args.composition:
        owned = gt["matched_entity_ids"].str.split(",").explode()
        positions = t_index.get_indexer(owned[owned != ""])
        matched_targets = np.zeros(len(targets), bool)
        matched_targets[positions[positions >= 0]] = True
        del owned, positions

    gt = gt[gt["source1_entity_id"].isin(set(queries["entity_id"].to_pylist()))]
    gt = gt.assign(t=gt["matched_entity_ids"].str.split(",")).explode("t")
    gt = gt[gt["t"] != ""]
    gq = q_index.get_indexer(gt["source1_entity_id"])
    gtt = t_index.get_indexer(gt["t"])
    assert (gq >= 0).all() and (gtt >= 0).all(), "ground truth ids not found"

    return (queries, targets, gq.astype(np.int64), gtt.astype(np.int64),
            total_s1, matched_targets)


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


def score_pairs(queries, targets, q, t, column, chunk):
    """token_set_ratio per pair, in batches so the string lists stay bounded."""
    from rapidfuzz import fuzz, process

    qa = queries[column].combine_chunks().fill_null("")
    ta = targets[column].combine_chunks().fill_null("")
    out = np.empty(len(q), np.float32)
    for start in range(0, len(q), chunk):
        end = min(start + chunk, len(q))
        out[start:end] = process.cpdist(
            qa.take(pa.array(q[start:end])).to_pylist(),
            ta.take(pa.array(t[start:end])).to_pylist(),
            scorer=fuzz.token_set_ratio, workers=-1,
        )
    return out


def prune_report(ks, union, per_pass, queries, targets, gt_codes, gq, n,
                 n_targets, chunk, record) -> None:
    """Rank each entity's union candidates by a cheap score; keep the top K.

    Scores compared:
      votes      how many blocking passes produced the pair (meta-blocking)
      name       rapidfuzz token_set_ratio on name_norm
      name+addr  the submitted ranking, `rank_scores`: name + address + 20 *
                 votes, with skeleton similarity for cross-script names
    """
    codes, votes = np.unique(np.concatenate(per_pass), return_counts=True)
    assert len(codes) == len(union), "vote counts are not aligned with the union"
    q, t = union // SHIFT, union % SHIFT

    t1 = time.perf_counter()
    name = score_pairs(queries, targets, q, t, "name_norm", chunk)
    submitted = rank_scores(queries, targets, q, t, votes, chunk=chunk)
    print(f"\nPruning the union to top K per entity "
          f"[scored {len(union):,} pairs in {time.perf_counter() - t1:.0f}s]\n"
          + HEADER)
    for label, score in (("votes", votes.astype(np.float32)),
                         ("name", name),
                         ("name+addr", submitted)):
        order = np.lexsort((-score, q))  # by entity, best score first
        rank = np.empty(len(q), np.int64)
        starts = np.r_[0, np.flatnonzero(np.diff(q[order])) + 1]
        rank[order] = np.arange(len(q)) - np.repeat(starts, np.diff(np.r_[starts, len(q)]))
        for k in ks:
            m = evaluate(union[rank < k], gt_codes, gq, n, n_targets)
            print(fmt_row(f"top{k} by {label}", m))
            record("topk", f"top{k} by {label}", m)


def fmt_row(label: str, m: dict, extra: str = "") -> str:
    return (f"{label:<26} {m['recall']:7.4f} {m['oracle_f05']:7.4f} "
            f"{m['mean']:8.1f} {m['p50']:5.0f} {m['p99']:6.0f} {m['max']:6.0f} "
            f"{m['pq']:7.4f} {m['rr']:.7f}{extra}")


HEADER = (f"{'strategy':<26} {'recall':>7} {'oracF05':>7} {'cand/ent':>8} "
          f"{'p50':>5} {'p99':>6} {'max':>6} {'pq':>7} {'rr':>9}")


def peak_rss_gb() -> float:
    if resource is None:
        return float("nan")  # Windows; every caller formats this as "nan"
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def build_strata(queries, targets, gq, gtt) -> dict[str, np.ndarray]:
    """Boolean masks over ground-truth PAIRS, saying where each one lives.

    Aggregate recall hides which population a miss came from; these say
    whether the pairs we lose are the address-less ones, the cross-script
    ones, or just India.
    """
    def col(table, name, rows):
        values = table[name].combine_chunks().fill_null("").to_numpy(zero_copy_only=False)
        return values[rows]

    q_script, t_script = col(queries, "name_script", gq), col(targets, "name_script", gtt)
    q_country = col(queries, "country", gq)
    strata = {
        "target has no address": col(targets, "address_norm", gtt) == "",
        "target has no state": col(targets, "state", gtt) == "",
        "cross-script names": q_script != t_script,
        "both sides latin": (q_script == "latin") & (t_script == "latin"),
    }
    for country in sorted({c for c in q_country if c}):
        strata[f"country {country}"] = q_country == country
    return strata


def strata_report(union, gt_codes, strata, record) -> None:
    """Recall within each ground-truth subset, not just overall."""
    hit = np.isin(gt_codes, union)
    print(f"\nRecall by ground-truth subset (overall {hit.mean():.4f})\n"
          f"{'subset':<26} {'pairs':>12} {'share':>7} {'recall':>8}")
    for label, mask in strata.items():
        pairs = int(mask.sum())
        if not pairs:
            continue
        subset_recall = hit[mask].mean()
        print(f"{label:<26} {pairs:>12,} {pairs / len(hit):>6.1%} "
              f"{subset_recall:>8.4f}")
        record("stratum", label, {"recall": subset_recall, "oracle_f05": float("nan"),
                                  "mean": float("nan"), "p50": float("nan"),
                                  "p99": float("nan"), "max": pairs,
                                  "pq": float("nan"), "rr": float("nan")})


def composition_report(union, gt_codes, matched_targets, record) -> None:
    """Split the WRONG candidates into planted fakes vs. someone else's record.

    Fakes dominating means the ranker needs address evidence; real records
    owned by another entity means it needs sharper name discrimination.
    """
    wrong = union[~np.isin(union, gt_codes)]
    if not len(wrong):
        return
    owned = matched_targets[wrong % SHIFT]
    other_entity, distractor = int(owned.sum()), int((~owned).sum())
    print(f"\nWrong candidates: {len(wrong):,}\n"
          f"  real record owned by another entity  {other_entity:>12,} "
          f"{other_entity / len(wrong):>7.1%}\n"
          f"  planted distractor (matches nobody)  {distractor:>12,} "
          f"{distractor / len(wrong):>7.1%}")
    for label, count in (("wrong: other entity", other_entity),
                         ("wrong: distractor", distractor)):
        record("composition", label,
               {"recall": count / len(wrong), "oracle_f05": float("nan"),
                "mean": float("nan"), "p50": float("nan"), "p99": float("nan"),
                "max": count, "pq": float("nan"), "rr": float("nan")})


def report_cap(cap, state, args, queries, targets, gt_codes, gq, gtt, n,
               n_targets, countries, total_s1, record, strata,
               matched_targets) -> None:
    """Print every report for one cap from its already-joined candidate sets."""
    union, per_pass = state["union"], state["per_pass"]
    print(f"\n{'=' * 104}\nmax block = {cap}\n{'=' * 104}")

    print("Each strategy alone\n" + HEADER)
    for label, m, extra in state["alone"]:
        print(fmt_row(label, m, extra))
        record("alone", label, m, cap)
    print("\nCumulative union (in the order given)\n" + HEADER)
    for label, m in state["running"]:
        print(fmt_row(label, m))
        record("cumulative", label, m, cap)

    full = evaluate(union, gt_codes, gq, n, n_targets)
    if len(per_pass) > 1:
        print("\nLeave-one-out: union WITHOUT each strategy; d_recall/d_cand "
              "are what it adds\n" + HEADER + "  d_recall   d_cand")
        for i, (strategy, _, _) in enumerate(state["alone"]):
            others = np.unique(np.concatenate(
                [c for j, c in enumerate(per_pass) if j != i]))
            m = evaluate(others, gt_codes, gq, n, n_targets)
            print(fmt_row("- " + strategy, m,
                          f"  {full['recall'] - m['recall']:+8.4f}"
                          f" {full['mean'] - m['mean']:+8.1f}"))
            record("leave_one_out", "- " + strategy, m, cap)
            del others

    print("\nFinal union by country\n" + HEADER)
    for country in sorted({c for c in countries if c}):
        m = evaluate(union, gt_codes, gq, n, n_targets, countries == country)
        print(fmt_row(country, m))
        record("country", country, m, cap)
    record("union", "union", full, cap)

    strata_report(union, gt_codes, strata, lambda k, l, m: record(k, l, m, cap))

    # Singletons have no true pair, so recall is undefined for them; what
    # matters is how much wrong material they are handed to reject.
    actual = np.bincount(gq, minlength=n)
    per_ent = np.bincount(union // SHIFT, minlength=n)
    singles = actual == 0
    if singles.any():
        print(f"\nSingletons: {singles.sum():,} entities, "
              f"{(per_ent[singles] > 0).mean():.1%} given at least one candidate, "
              f"{per_ent[singles].mean():.1f} candidates each on average")

    if matched_targets is not None:
        composition_report(union, gt_codes, matched_targets,
                           lambda k, l, m: record(k, l, m, cap))

    print(f"\nProjected candidate pairs on full train S1: "
          f"{full['mean'] * total_s1 / 1e6:,.1f}M   peak RSS {peak_rss_gb():.1f} GB")

    if args.topk:
        prune_report(args.topk, union, per_pass, queries, targets, gt_codes,
                     gq, n, n_targets, args.score_chunk,
                     lambda kind, label, m: record(kind, label, m, cap))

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


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    queries, targets, gq, gtt, total_s1, matched_targets = load(args)
    n, n_targets = len(queries), len(targets)
    assert n_targets < SHIFT, (
        f"{n_targets:,} targets >= 2**24; pair codes would collide — raise SHIFT")
    gt_codes = gq * SHIFT + gtt
    countries = queries["country"].to_numpy(zero_copy_only=False)
    strata = build_strata(queries, targets, gq, gtt)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    caps = args.max_block
    print(f"{n:,} query S1 entities (of {total_s1:,}), {n_targets:,} targets, "
          f"{len(gt_codes):,} true pairs, caps {caps}  "
          f"[loaded in {time.perf_counter() - t0:.0f}s]\n")

    rows: list[dict] = []

    def record(kind, label, m, cap=None):
        rows.append({"run": run_id, "seed": args.seed, "sample": n,
                     "max_block": cap, "kind": kind, "label": label,
                     **{k: m[k] for k in METRICS}})

    # Keys are built once per strategy and joined at every cap; building them
    # over the 10M-row target table is what costs, not the join.
    state = {cap: {"union": np.empty(0, np.int64), "per_pass": [],
                   "alone": [], "running": []} for cap in caps}
    for strategy in args.strategies:
        t1 = time.perf_counter()
        qr, qk = block_keys(queries, strategy, query=True)
        tr, tk = block_keys(targets, strategy)
        built = time.perf_counter() - t1
        for cap in caps:
            t2 = time.perf_counter()
            pairs, sizes = join_blocks(qr, qk, tr, tk, cap)
            codes = pairs["q"].to_numpy(np.int64) * SHIFT + pairs["t"].to_numpy(np.int64)
            st = state[cap]
            st["union"] = np.union1d(st["union"], codes)
            st["per_pass"].append(codes)
            st["alone"].append((
                strategy, evaluate(codes, gt_codes, gq, n, n_targets),
                (f"  blocks>cap {(sizes > cap).sum() if cap else 0:,}/{len(sizes):,}"
                 f"  {built + time.perf_counter() - t2:.0f}s")))
            st["running"].append(("+ " + strategy,
                                  evaluate(st["union"], gt_codes, gq, n, n_targets)))
            print(f"  {strategy:<22} cap {cap:<5} "
                  f"{len(codes):>12,} pairs  [{built + time.perf_counter() - t2:.0f}s]",
                  flush=True)
        del qr, qk, tr, tk

    for cap in caps:
        report_cap(cap, state[cap], args, queries, targets, gt_codes, gq, gtt,
                   n, n_targets, countries, total_s1, record, strata,
                   matched_targets)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        new = not args.out.exists()
        with args.out.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            if new:
                writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {args.out}")
    print(f"total {time.perf_counter() - t0:.0f}s, peak RSS {peak_rss_gb():.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
