"""Preprocess one data split and cache the derived fields as parquet.

Train is the only split used while developing rules. The same command can
later run on test because it reads no labels and does not change raw fields.

Usage:
    python scripts/preprocess.py --data-dir data/train --split train
"""

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows has no `resource`; peak RSS is then unreported.
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.pipeline import _cache_path, read_tsv  # noqa: E402
from business_entity_resolution.preprocessing.records import (  # noqa: E402
    write_preprocessed_parquet,
)


def cache_ground_truth(args) -> None:
    """Cache <split>_ground_truth.tsv as parquet.

    A declared output, not a side effect of whichever stage happened to read
    the TSV first: scripts/blocking_experiments.py prefers this file and falls
    back to the TSV. The test split has no labels, so there is nothing to do.
    """
    source = args.data_dir / f"{args.split}_ground_truth.tsv"
    if not source.exists():
        print(f"ground truth: no labels for split {args.split}")
        return
    output = _cache_path(source, args.cache_dir)
    if args.force and output.exists():
        output.unlink()
    started = time.perf_counter()
    rows = len(read_tsv(source, args.cache_dir))
    print(f"ground truth: {rows:,} rows in {time.perf_counter() - started:.1f}s, "
          f"cache {output.stat().st_size / 1e6:.1f} MB ({output})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/train", type=Path)
    parser.add_argument("--split", default="train", choices=("train", "test"))
    parser.add_argument("--cache-dir", default="data/cache", type=Path)
    parser.add_argument("--sources", nargs="+", default=["1", "2", "3"])
    parser.add_argument("--chunk-size", default=100_000, type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = []
    for source in args.sources:
        source_path = args.data_dir / f"{args.split}_source{source}.tsv"
        output = (
            args.cache_dir / args.split / f"preprocessed_source{source}.parquet"
        )
        if (
            output.exists()
            and not args.force
            # The raw TSVs get deleted to reclaim disk once they are cached;
            # a source that is gone cannot have changed.
            and (not source_path.exists()
                 or output.stat().st_mtime >= source_path.stat().st_mtime)
        ):
            print(f"source {source}: cache is current ({output})")
            continue
        started = time.perf_counter()
        records = read_tsv(source_path, args.cache_dir)
        write_preprocessed_parquet(records, output, chunk_size=args.chunk_size)
        elapsed = time.perf_counter() - started
        peak_bytes = None
        if resource is not None:
            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Darwin reports bytes, Linux (the run host) kilobytes; record bytes
            # so the key name is true on both.
            peak_bytes = maxrss if sys.platform == "darwin" else maxrss * 1024
        item = {
            "source": source,
            "rows": len(records),
            "seconds": round(elapsed, 1),
            "rows_per_second": round(len(records) / elapsed),
            "output_bytes": output.stat().st_size,
            "peak_rss_bytes": peak_bytes,
        }
        metrics.append(item)
        print(
            f"source {source}: {item['rows']:,} rows in {item['seconds']}s "
            f"({item['rows_per_second']:,} rows/s), "
            f"cache {item['output_bytes'] / 1e6:.1f} MB"
        )
        del records
    cache_ground_truth(args)
    metrics_path = args.cache_dir / args.split / "preprocess_metrics.json"
    if metrics:  # a fully cached run measured nothing; keep the real timings
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
