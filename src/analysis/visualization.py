"""
Visualisation utilities for experiment result comparison.

All plot functions accept a DataFrame (from load_all_results()) and derive
values from actual experiment results rather than hardcoded data.
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from config import RESULTS_ROOT

SPLITS = ["001pct", "010pct", "050pct", "100pct"]
MODELS = ["SVM", "RandomForest", "LightGBM", "CatBoost", "Ensemble"]

_BB_STYLE = {
    "resnet50":        {"linestyle": "--", "marker": "o", "color": "#FF6B6B"},
    "swin_transformer":{"linestyle": "-.", "marker": "^", "color": "#FFD93D"},
    "dinov2":          {"linestyle": "-",  "marker": "s", "color": "#4ECDC4"},
}


def _save(fig, name: str, out_dir: Path):
    path = out_dir / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {path}")


def _pivot(df: pd.DataFrame, metric: str) -> dict:
    """Return {backbone: {model: [value_per_split]}} with nan for missing cells."""
    result = {}
    for bb in df["Backbone"].unique():
        result[bb] = {}
        for model in MODELS:
            vals = []
            for split in SPLITS:
                row = df[
                    (df["Backbone"] == bb) &
                    (df["Model"] == model) &
                    (df["Split"] == split)
                ]
                vals.append(float(row[metric].iloc[0]) if not row.empty else float("nan"))
            result[bb][model] = vals
    return result


def plot_accuracy_line(df: pd.DataFrame, out_dir: Path = RESULTS_ROOT):
    """Fig 1 — accuracy per split for each model × backbone."""
    acc_data = _pivot(df, "accuracy")
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    for bb, model_data in acc_data.items():
        style = _BB_STYLE.get(bb, {"linestyle": "-", "marker": "o", "color": None})
        for model, vals in model_data.items():
            ax.plot(SPLITS, vals, marker=style["marker"], linestyle=style["linestyle"],
                    color=style["color"], linewidth=2, markersize=7,
                    label=f"{bb}-{model}", alpha=0.85)
    ax.set_xlabel("Dataset Split", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Accuracy by Backbone & Classifier", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7, ncol=3, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.tight_layout()
    _save(fig, "comparison_1_accuracy_line.png", out_dir)


def plot_f1_line(df: pd.DataFrame, out_dir: Path = RESULTS_ROOT):
    """Fig 2 — F1-macro per split for each model × backbone."""
    f1_data = _pivot(df, "f1_macro")
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    for bb, model_data in f1_data.items():
        style = _BB_STYLE.get(bb, {"linestyle": "-", "marker": "o", "color": None})
        for model, vals in model_data.items():
            ax.plot(SPLITS, vals, marker=style["marker"], linestyle=style["linestyle"],
                    color=style["color"], linewidth=2, markersize=7,
                    label=f"{bb}-{model}", alpha=0.85)
    ax.set_xlabel("Dataset Split", fontsize=12, fontweight="bold")
    ax.set_ylabel("F1-macro", fontsize=12, fontweight="bold")
    ax.set_title("F1-macro by Backbone & Classifier", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7, ncol=3, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.tight_layout()
    _save(fig, "comparison_2_f1_line.png", out_dir)


def _diff_heatmap(data_a: dict, data_b: dict, title: str, fname: str, out_dir: Path):
    """Heatmap of (b − a) × 100 per model × split."""
    diff = np.array([
        [
            (data_b[m][j] - data_a[m][j]) * 100
            if not (np.isnan(data_b[m][j]) or np.isnan(data_a[m][j])) else np.nan
            for j in range(len(SPLITS))
        ]
        for m in MODELS
    ])
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(diff, cmap="RdYlGn", aspect="auto", vmin=0, vmax=6)
    ax.set_xticks(range(len(SPLITS))); ax.set_xticklabels(SPLITS)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels(MODELS)
    ax.set_xlabel("Dataset Split", fontsize=12, fontweight="bold")
    ax.set_ylabel("Classifier", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")
    for i in range(len(MODELS)):
        for j in range(len(SPLITS)):
            val = diff[i, j]
            ax.text(j, i, f"{val:.2f}%" if not np.isnan(val) else "N/A",
                    ha="center", va="center", fontsize=9, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Difference (%)")
    plt.tight_layout()
    _save(fig, fname, out_dir)


def plot_accuracy_heatmap(df: pd.DataFrame, out_dir: Path = RESULTS_ROOT):
    """Fig 3 — accuracy difference heatmap (DINOv2 − ResNet50)."""
    acc_data = _pivot(df, "accuracy")
    if "dinov2" not in acc_data or "resnet50" not in acc_data:
        print("  [skip] accuracy heatmap requires both dinov2 and resnet50 results")
        return
    _diff_heatmap(acc_data["resnet50"], acc_data["dinov2"],
                  "Accuracy Difference: DINOv2 − ResNet50 (%) [green = better]",
                  "comparison_3_accuracy_heatmap.png", out_dir)


def plot_f1_heatmap(df: pd.DataFrame, out_dir: Path = RESULTS_ROOT):
    """Fig 5 — F1-macro difference heatmap (DINOv2 − ResNet50)."""
    f1_data = _pivot(df, "f1_macro")
    if "dinov2" not in f1_data or "resnet50" not in f1_data:
        print("  [skip] F1 heatmap requires both dinov2 and resnet50 results")
        return
    _diff_heatmap(f1_data["resnet50"], f1_data["dinov2"],
                  "F1-macro Difference: DINOv2 − ResNet50 (%) [green = better]",
                  "comparison_5_f1_heatmap.png", out_dir)


def plot_avg_accuracy_bar(df: pd.DataFrame, out_dir: Path = RESULTS_ROOT):
    """Fig 4 — average accuracy per classifier × backbone."""
    backbones = [bb for bb in ["resnet50", "swin_transformer", "dinov2"]
                 if bb in df["Backbone"].unique()]
    x = np.arange(len(MODELS))
    w = 0.8 / len(backbones)

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, bb in enumerate(backbones):
        avgs = [df[(df["Backbone"] == bb) & (df["Model"] == m)]["accuracy"].mean()
                for m in MODELS]
        offset = (i - len(backbones) / 2 + 0.5) * w
        color = _BB_STYLE.get(bb, {}).get("color", f"C{i}")
        bars = ax.bar(x + offset, avgs, w, label=bb,
                      color=color, alpha=0.85, edgecolor="black", linewidth=1.2)
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xlabel("Classifier", fontsize=12, fontweight="bold")
    ax.set_ylabel("Average Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Average Accuracy (all splits)", fontsize=13, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(MODELS, rotation=45, ha="right")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")
    plt.tight_layout()
    _save(fig, "comparison_4_accuracy_bar.png", out_dir)


def plot_cumulative_diff_bar(df: pd.DataFrame, out_dir: Path = RESULTS_ROOT):
    """Fig 6 — cumulative accuracy + F1 difference (DINOv2 − ResNet50) across all splits."""
    acc_data = _pivot(df, "accuracy")
    f1_data  = _pivot(df, "f1_macro")
    if "dinov2" not in acc_data or "resnet50" not in acc_data:
        print("  [skip] cumulative diff bar requires both dinov2 and resnet50 results")
        return

    total_acc = [
        sum(
            (acc_data["dinov2"][m][j] - acc_data["resnet50"][m][j]) * 100
            for j in range(len(SPLITS))
            if not (np.isnan(acc_data["dinov2"][m][j]) or np.isnan(acc_data["resnet50"][m][j]))
        )
        for m in MODELS
    ]
    total_f1 = [
        sum(
            (f1_data["dinov2"][m][j] - f1_data["resnet50"][m][j]) * 100
            for j in range(len(SPLITS))
            if not (np.isnan(f1_data["dinov2"][m][j]) or np.isnan(f1_data["resnet50"][m][j]))
        )
        for m in MODELS
    ]

    x = np.arange(len(MODELS)); w = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - w / 2, total_acc, w, label="Accuracy",
                color="#95E1D3", alpha=0.8, edgecolor="black", linewidth=1.5)
    b2 = ax.bar(x + w / 2, total_f1, w, label="F1-macro",
                color="#F38181", alpha=0.8, edgecolor="black", linewidth=1.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h,
                    f"{h:.2f}%", ha="center",
                    va="bottom" if h >= 0 else "top",
                    fontsize=9, fontweight="bold")
    ax.set_xlabel("Classifier", fontsize=12, fontweight="bold")
    ax.set_ylabel("Cumulative Difference (%)", fontsize=12, fontweight="bold")
    ax.set_title("Cumulative Difference DINOv2 − ResNet50 (sum across all splits)",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(MODELS, rotation=45, ha="right")
    ax.legend(fontsize=11); ax.axhline(0, color="black", linewidth=1)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")
    plt.tight_layout()
    _save(fig, "comparison_6_cumulative_diff.png", out_dir)


def generate_all_plots(out_dir: Path, df: pd.DataFrame):
    """Generate all 6 comparison figures from actual results data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy_line(df, out_dir)
    plot_f1_line(df, out_dir)
    plot_accuracy_heatmap(df, out_dir)
    plot_avg_accuracy_bar(df, out_dir)
    plot_f1_heatmap(df, out_dir)
    plot_cumulative_diff_bar(df, out_dir)
    print("\n✓ All 6 figures saved.")
