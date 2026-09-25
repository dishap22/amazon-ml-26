"""Run the pipeline on the test split and write both submission files.

Usage:
    python scripts/predict.py --data-dir data/test --output-dir output
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/test", type=Path)
    parser.add_argument("--output-dir", default="output", type=Path)
    parser.add_argument("--model", default="artifacts/matcher.pkl", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raise NotImplementedError("wire up run_pipeline() here")


if __name__ == "__main__":
    raise SystemExit(main())
