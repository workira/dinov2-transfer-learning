"""
Result loading and analysis utilities.

load_all_results()       — concatenates all summary.csv files into one DataFrame.
extract_hyperparameters()— reads params.json files for each experiment.
generate_analysis_report()— produces a Markdown analysis report.
"""
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

from config import RESULTS_ROOT

SPLITS    = ["001pct", "010pct", "050pct", "100pct"]
BACKBONES = ["resnet50", "swin_transformer", "dinov2"]
MODELS    = ["SVM", "RandomForest", "LightGBM", "CatBoost", "Ensemble"]

# Train counts include 4× rotation augmentation; val counts are unaugmented.
_SPLIT_SIZES = {
    "001pct": "3,600 train + 100 val",
    "010pct": "36,000 train + 1,000 val",
    "050pct": "180,000 train + 5,000 val",
    "100pct": "360,000 train + 10,000 val",
}


def load_all_results(results_dir: Path = RESULTS_ROOT) -> pd.DataFrame:
    """Load and concatenate all summary.csv files."""
    frames = []
    for split in SPLITS:
        for backbone in BACKBONES:
            path = results_dir / split / backbone / "summary.csv"
            if path.exists():
                df = pd.read_csv(path)
                df["Split"]   = split
                df["Backbone"] = backbone
                frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[["Split", "Backbone", "Model", "accuracy", "f1_macro"]]
    return combined


def extract_hyperparameters(results_dir: Path = RESULTS_ROOT) -> dict:
    """Read key hyperparameters from params.json files."""
    hyperparams = defaultdict(dict)

    _key_fields = {
        "SVM":          ["clf__alpha", "clf__penalty"],
        "RandomForest": ["n_estimators", "max_depth"],
        "LightGBM":     ["n_estimators", "learning_rate", "num_leaves"],
        "CatBoost":     ["iterations", "depth", "learning_rate", "l2_leaf_reg", "subsample"],
    }

    for split in SPLITS:
        for backbone in BACKBONES:
            for model in MODELS:
                path = results_dir / split / backbone / model / "params.json"
                if not path.exists():
                    continue
                try:
                    params = json.loads(path.read_text())
                    fields = _key_fields.get(model, [])
                    hyperparams[(split, backbone, model)] = {
                        f: params.get(f, "N/A") for f in fields
                    }
                except Exception as exc:
                    print(f"  ⚠ Could not read {path}: {exc}")

    return hyperparams


def generate_analysis_report(df: pd.DataFrame, hyperparams: dict) -> str:
    """Generate a Markdown report summarising all experimental results."""
    lines = [
        "# Experiment Results Analysis\n",
        "Summary of accuracy and F1-macro across all splits, backbones, and classifiers.\n",
        "\n## Detailed Results\n",
    ]

    for split in SPLITS:
        lines.append(f"\n### Split: {split}\n")
        lines.append(f"*Data volume: {_SPLIT_SIZES[split]}*\n")
        split_df = df[df["Split"] == split]

        for backbone in BACKBONES:
            bdf = split_df[split_df["Backbone"] == backbone]
            if bdf.empty:
                continue
            lines.append(f"\n#### Backbone: {backbone.upper()}\n")
            lines.append("| Model | Accuracy | F1-macro |\n")
            lines.append("|-------|----------|----------|\n")
            for _, row in bdf.iterrows():
                lines.append(
                    f"| {row['Model']} | {row['accuracy']:.4f} | {row['f1_macro']:.4f} |\n"
                )

            lines.append("\n**Best hyperparameters:**\n")
            for _, row in bdf.iterrows():
                key = (split, backbone, row["Model"])
                if key in hyperparams:
                    params = hyperparams[key]
                    lines.append(f"\n- **{row['Model']}:** " +
                                 ", ".join(f"{k}={v}" for k, v in params.items()) + "\n")

    lines.append("\n---\n\n## Summary\n")

    # Best model per split
    lines.append("\n### Best model per split\n")
    lines.append("| Split | Model | Backbone | Accuracy | F1-macro |\n")
    lines.append("|-------|-------|----------|----------|----------|\n")
    for split in SPLITS:
        sdf = df[df["Split"] == split]
        if sdf.empty:
            continue
        best = sdf.loc[sdf["accuracy"].idxmax()]
        lines.append(
            f"| {split} | {best['Model']} | {best['Backbone']} "
            f"| {best['accuracy']:.4f} | {best['f1_macro']:.4f} |\n"
        )

    # Average per backbone
    lines.append("\n### Average performance by backbone\n")
    lines.append("| Backbone | Avg Accuracy | Avg F1-macro |\n")
    lines.append("|----------|-------------|-------------|\n")
    for backbone in BACKBONES:
        bdf = df[df["Backbone"] == backbone]
        if bdf.empty:
            continue
        lines.append(
            f"| {backbone} | {bdf['accuracy'].mean():.4f} | {bdf['f1_macro'].mean():.4f} |\n"
        )

    # Average per model
    lines.append("\n### Average performance by classifier\n")
    lines.append("| Model | Avg Accuracy | Avg F1-macro |\n")
    lines.append("|-------|-------------|-------------|\n")
    for model in MODELS:
        mdf = df[df["Model"] == model]
        if mdf.empty:
            continue
        lines.append(
            f"| {model} | {mdf['accuracy'].mean():.4f} | {mdf['f1_macro'].mean():.4f} |\n"
        )

    return "".join(lines)
