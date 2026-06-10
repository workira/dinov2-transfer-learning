"""
Classifier definitions and training helpers.

Each train_*() function returns (fitted_model, scaler_or_None).
run_random_search() wraps RandomizedSearchCV with auto n_iter.
ensemble_predict() does soft-voting without refitting.
"""
from typing import Optional

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
import lightgbm as lgb
from catboost import CatBoostClassifier

from config import SEED


# ---------------------------------------------------------------------------
# Shared search helper
# ---------------------------------------------------------------------------

def run_random_search(estimator, param_dist: dict, X, y, n_iter: int = None):
    """RandomizedSearchCV with auto n_iter based on dataset size."""
    if n_iter is None:
        n = len(X)
        n_iter = 5 if n < 5_000 else (8 if n < 20_000 else 10)

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="accuracy",
        cv=3,
        n_jobs=-1,
        pre_dispatch="all",
        verbose=1,
        random_state=SEED,
    )
    search.fit(X, y)
    print(f"      best params: {search.best_params_}")
    return search.best_estimator_


# ---------------------------------------------------------------------------
# 1. SVM (SGD approximation)
# ---------------------------------------------------------------------------

def train_svm(X_train, y_train, X_val, y_val, tune: bool = False):
    print("  [SVM] Training SVM via SGD...")
    if tune:
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SGDClassifier(loss="hinge", n_jobs=-1,
                                  random_state=SEED, early_stopping=True)),
        ])
        params = {
            "clf__alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            "clf__penalty": ["l2", "l1"],
        }
        return run_random_search(pipeline, params, X_train, y_train), None
    else:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        clf = SGDClassifier(loss="hinge", n_jobs=-1, random_state=SEED)
        clf.fit(X_tr, y_train)
        return clf, scaler


# ---------------------------------------------------------------------------
# 2. Random Forest
# ---------------------------------------------------------------------------

def train_random_forest(X_train, y_train, X_val, y_val, tune: bool = False):
    print("  [RF] Training Random Forest...")
    if tune:
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
        params = {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
        }
        return run_random_search(clf, params, X_train, y_train), None
    else:
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
        clf.fit(X_train, y_train)
        return clf, None


# ---------------------------------------------------------------------------
# 3. LightGBM
# ---------------------------------------------------------------------------

def train_lightgbm(X_train, y_train, X_val, y_val, tune: bool = False):
    print("  [LGBM] Training LightGBM...")
    if tune:
        clf = lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1)
        params = {
            "n_estimators": [100, 300],
            "learning_rate": [0.05, 0.1],
            "num_leaves": [31, 63],
        }
        return run_random_search(clf, params, X_train, y_train), None
    else:
        clf = lgb.LGBMClassifier(n_estimators=100, random_state=SEED,
                                  verbose=-1, n_jobs=-1)
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)])
        return clf, None


# ---------------------------------------------------------------------------
# 4. CatBoost
# ---------------------------------------------------------------------------

def train_catboost(X_train, y_train, X_val, y_val, tune: bool = False):
    print("  [CB] Training CatBoost...")
    common_kwargs = dict(
        verbose=0,
        random_seed=SEED,
        allow_writing_files=False,
        thread_count=6,
    )
    if tune:
        clf = CatBoostClassifier(**common_kwargs, early_stopping_rounds=30, eval_metric="Accuracy")
        params = {
            "iterations": [300, 500],
            "depth": [4, 6],
            "learning_rate": [0.05, 0.1],
            "l2_leaf_reg": [1, 5],
        }
        best = run_random_search(clf, params, X_train, y_train, n_iter=5)
        # Refit with early stopping on val set
        best_p = {
            k: v for k, v in best.get_params().items()
            if k not in ("allow_writing_files", "verbose", "random_seed",
                         "thread_count", "early_stopping_rounds", "eval_metric",
                         "iterations")
        }
        final = CatBoostClassifier(iterations=500, early_stopping_rounds=30, **best_p, **common_kwargs)
        final.fit(X_train, y_train, eval_set=(X_val, y_val))
        return final, None
    else:
        clf = CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.1,
            early_stopping_rounds=50,
            **common_kwargs,
        )
        clf.fit(X_train, y_train, eval_set=(X_val, y_val))
        return clf, None


# ---------------------------------------------------------------------------
# 5. Ensemble (soft voting — no refit)
# ---------------------------------------------------------------------------

def ensemble_predict(trained_models: dict, X) -> Optional[np.ndarray]:
    """
    Soft-vote over all models that support predict_proba.
    SVM (hinge loss) is skipped automatically.
    """
    proba_list = []
    for name, model in trained_models.items():
        if name == "SVM":
            continue
        try:
            proba_list.append(model.predict_proba(X))
        except Exception as exc:
            print(f"  ⚠ Skipping {name} in ensemble: {exc}")

    if not proba_list:
        return None

    return np.argmax(np.mean(proba_list, axis=0), axis=1)
