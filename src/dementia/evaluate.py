"""Evaluation protocols.

``leakage_free_cv``  – StratifiedGroupKFold by subject; oversampling happens inside
                        the training fold only. This is the number to report.
``leaky_protocol``   – reproduces the original notebooks (oversample the whole dataset,
                        then a random row-level split). Kept only to show how much the
                        old numbers were inflated by duplicated rows and shared subjects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils import resample

from .data import TARGET


def scores(y_true, y_pred, y_prob) -> dict[str, float]:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }
    try:
        out["macro_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        out["macro_auc"] = float("nan")
    return out


def leakage_free_cv(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5,
                    n_repeats: int = 3, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Repeated subject-grouped CV. Returns per-fold scores and pooled out-of-fold predictions
    (from the first repeat) for confusion matrices."""
    fold_rows = []
    oof_pred = np.full(len(y), -1)
    oof_prob = np.zeros((len(y), 3))
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, te) in enumerate(cv.split(X, y, groups)):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            prob = m.predict_proba(X.iloc[te])
            pred = np.asarray(m.classes_)[prob.argmax(1)]
            full = np.zeros((len(te), 3))
            full[:, np.asarray(m.classes_, dtype=int)] = prob
            fold_rows.append({"repeat": r, "fold": k, **scores(y.iloc[te], pred, full)})
            if r == 0:
                oof_pred[te], oof_prob[te] = pred, full
    return pd.DataFrame(fold_rows), oof_pred, oof_prob


def leaky_protocol(model, df: pd.DataFrame, X_cols: list[str], seed: int = 42) -> dict[str, float]:
    majority = df[TARGET].value_counts().max()
    parts = [resample(g, replace=True, n_samples=majority, random_state=seed) if len(g) < majority else g
             for _, g in df.groupby(TARGET)]
    bal = pd.concat(parts)
    X, y = bal[X_cols], bal[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    m = clone(model).fit(Xtr, ytr)
    prob = m.predict_proba(Xte)
    return scores(yte, np.asarray(m.classes_)[prob.argmax(1)], prob)


def summarize(fold_scores: pd.DataFrame) -> dict[str, str]:
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc"]
    return {c: f"{fold_scores[c].mean():.3f} ± {fold_scores[c].std():.3f}" for c in cols}


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
