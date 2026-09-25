"""Train the matching model on the training split.

Usage:
    python scripts/train.py --data-dir data/train --model-out artifacts/matcher.pkl
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.models.train import train_matcher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/train", type=Path)
    parser.add_argument("--model-out", default="artifacts/matcher.pkl", type=Path)
    parser.add_argument("--val-fraction", default=0.2, type=float)
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raise NotImplementedError("wire up train_matcher() here")


if __name__ == "__main__":
    raise SystemExit(main())
