"""
Step 3 — Result Analysis & Visualisation

Loads all summary.csv files, generates a Markdown report, and produces
6 comparison figures (DINOv2 vs ResNet50).

Usage:
    python scripts/analyze_results.py
    python scripts/analyze_results.py --no-plots
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULTS_ROOT
from src.analysis.results import (
    load_all_results, extract_hyperparameters, generate_analysis_report,
)
from src.analysis.visualization import generate_all_plots


def parse_args():
    parser = argparse.ArgumentParser(description="Analyse experiment results")
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip figure generation",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=RESULTS_ROOT,
        help="Path to results directory",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading results...")
    df = load_all_results(args.results_dir)

    if df.empty:
        print("No results found. Run scripts/run_experiments.py first.")
        sys.exit(1)

    print(f"Loaded {len(df)} rows across "
          f"{df['Split'].nunique()} splits × {df['Backbone'].nunique()} backbones.\n")

    hyperparams = extract_hyperparameters(args.results_dir)
    report = generate_analysis_report(df, hyperparams)

    report_path = args.results_dir / "results_analysis.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Markdown report saved → {report_path}")

    print("\n" + "=" * 60)
    print(report)
    print("=" * 60)

    if not args.no_plots:
        print("\nGenerating comparison figures...")
        generate_all_plots(args.results_dir, df)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
