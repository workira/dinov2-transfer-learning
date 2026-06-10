"""
Step 2 — Classifier Training & Evaluation

Trains all classifiers for each (split, backbone) pair and saves results
under data/results/.

Usage:
    python scripts/run_experiments.py
    python scripts/run_experiments.py --backbones dinov2 --splits 001pct 010pct
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import BACKBONES, SPLIT_RATIOS
from src.training.experiment import run_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Run classification experiments")
    parser.add_argument(
        "--backbones", nargs="+", default=BACKBONES,
        choices=["resnet50", "swin_transformer", "dinov2"],
    )
    parser.add_argument(
        "--splits", nargs="+", default=list(SPLIT_RATIOS.keys()),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("BENCHMARKING SUITE")
    print(f"  Splits   : {args.splits}")
    print(f"  Backbones: {args.backbones}")
    print("=" * 60)

    for split in args.splits:
        for backbone in args.backbones:
            try:
                run_experiment(split, backbone)
            except FileNotFoundError as exc:
                print(f"\n[SKIP] {split}/{backbone}: feature file not found — {exc}")
                print("  Run scripts/extract_features.py first.")
            except Exception as exc:
                print(f"\n[ERROR] {split}/{backbone}: {exc}")
                traceback.print_exc()

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
