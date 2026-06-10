"""
Experiment runner and result persistence.

load_train_val_test_features() — loads pre-extracted .pt files.
save_evaluation_results()       — evaluates a model and saves metrics/confusion matrix.
run_experiment()                — full pipeline for one (split, backbone) pair.
"""
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix,
)

from config import FEATURES_ROOT, RESULTS_ROOT, SEED
from src.training.classifiers import (
    train_svm, train_random_forest,
    train_lightgbm, train_catboost, ensemble_predict,
)


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------

def load_train_val_test_features(split_name: str, backbone_name: str) -> tuple:
    """
    Load pre-extracted .pt files produced by scripts/extract_features.py.

    Returns:
        (train_data, val_data, test_data)  — each is a dict with keys:
        "embeddings" (np.ndarray), "labels" (np.ndarray), "class_names" (list)
    """
    def _load(path: Path) -> dict:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return {k: v.numpy() if isinstance(v, torch.Tensor) else v
                for k, v in payload.items()}

    test_data = _load(FEATURES_ROOT / f"test/{backbone_name}.pt")
    train_data = _load(FEATURES_ROOT / split_name / f"train/{backbone_name}.pt")
    val_data   = _load(FEATURES_ROOT / split_name / f"val/{backbone_name}.pt")

    print(
        f"[data] [{split_name}] "
        f"train={len(train_data['labels'])} (4×aug) | "
        f"val={len(val_data['labels'])} | "
        f"test={len(test_data['labels'])}"
    )
    return train_data, val_data, test_data


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------

def save_evaluation_results(
    model, X_test, y_test, scaler, class_names: list, save_dir: Path,
    y_pred: np.ndarray = None,
) -> dict:
    """
    Evaluate model on test set and save artefacts to save_dir:
      model.pkl, scaler.pkl, params.json, metrics.json, confusion_matrix.png

    Args:
        model     : Fitted sklearn-compatible estimator (or None for ensemble)
        X_test    : Test feature matrix
        y_test    : True labels
        scaler    : Fitted StandardScaler (or None if model is a Pipeline)
        class_names: Ordered list of class name strings
        save_dir  : Directory to write artefacts
        y_pred    : Pre-computed predictions (for ensemble; skips model.predict)

    Returns:
        {"accuracy": float, "f1_macro": float}
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    if model is not None:
        with open(save_dir / "model.pkl", "wb") as f:
            pickle.dump(model, f)

        if scaler is not None:
            with open(save_dir / "scaler.pkl", "wb") as f:
                pickle.dump(scaler, f)

        try:
            params = {k: str(v) for k, v in model.get_params().items()}
            with open(save_dir / "params.json", "w") as f:
                json.dump(params, f, indent=4)
        except Exception as exc:
            print(f"  ⚠ Could not save params: {exc}")

    # Predict
    if y_pred is None:
        X_eval = scaler.transform(X_test) if scaler is not None else X_test
        y_pred = model.predict(X_eval)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="macro")

    report = classification_report(y_test, y_pred,
                                   target_names=class_names, output_dict=True)
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=4)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Acc: {acc:.4f}  F1: {f1:.4f}")
    plt.tight_layout()
    plt.savefig(save_dir / "confusion_matrix.png")
    plt.close()

    return {"accuracy": acc, "f1_macro": f1}


# ---------------------------------------------------------------------------
# Full experiment
# ---------------------------------------------------------------------------

def run_experiment(split_name: str, backbone_name: str) -> pd.DataFrame:
    """
    Run all classifiers for one (split, backbone) pair.

    Saves results under RESULTS_ROOT / split_name / backbone_name / <Model>/
    and a summary CSV at the backbone level.

    Returns:
        summary DataFrame with columns [Model, accuracy, f1_macro]
    """
    print(f"\n{'=' * 60}")
    print(f" EXPERIMENT: {split_name} | {backbone_name}")
    print(f"{'=' * 60}")

    train_d, val_d, test_d = load_train_val_test_features(split_name, backbone_name)
    class_names = train_d["class_names"]

    X_tr,  y_tr  = train_d["embeddings"], train_d["labels"]
    X_val, y_val = val_d["embeddings"],   val_d["labels"]
    X_te,  y_te  = test_d["embeddings"],  test_d["labels"]

    base_dir = RESULTS_ROOT / split_name / backbone_name
    summary = []
    trained_models = {}

    # Helper to run one classifier
    def _run(name, train_fn):
        clf, scaler = train_fn(X_tr, y_tr, X_val, y_val, tune=True)
        met = save_evaluation_results(clf, X_te, y_te, scaler,
                                      class_names, base_dir / name)
        summary.append({"Model": name, **met})
        trained_models[name] = clf
        print(f"  [{name}] acc={met['accuracy']:.4f}  f1={met['f1_macro']:.4f}")

    _run("SVM",          train_svm)
    _run("RandomForest", train_random_forest)
    _run("LightGBM",     train_lightgbm)
    _run("CatBoost",     train_catboost)

    # Ensemble (soft voting, no refit)
    print("  [Ensemble] Soft-voting...")
    y_ens = ensemble_predict(trained_models, X_te)
    if y_ens is not None:
        met = save_evaluation_results(None, X_te, y_te, None,
                                      class_names, base_dir / "Ensemble",
                                      y_pred=y_ens)
        summary.append({"Model": "Ensemble", **met})
        print(f"  [Ensemble] acc={met['accuracy']:.4f}  f1={met['f1_macro']:.4f}")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(base_dir / "summary.csv", index=False)
    print(f"\n✓ Done: {split_name} | {backbone_name}")
    print(summary_df.to_string(index=False))
    return summary_df
