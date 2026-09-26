"""Run the pipeline on a split and write both submission files.

Uses the preprocessed cache and a matcher saved by scripts/train.py.
Do not point --data-dir at the test files until the train holdout is accepted.

Usage:
    python scripts/predict.py --cache-dir data/cache/train --output-dir output --model artifacts/matcher.pkl
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/test", type=Path)
    parser.add_argument("--cache-dir", default=None, type=Path,
                        help="Preprocessed parquet folder. Defaults to data/cache/<split>.")
    parser.add_argument("--output-dir", default="output", type=Path)
    parser.add_argument("--model", default="artifacts/matcher.pkl", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--chunk-size", default=20_000, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_pipeline(
        args.data_dir,
        args.output_dir,
        split=args.split,
        model_path=args.model,
        cache_dir=args.cache_dir,
        chunk_size=args.chunk_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
