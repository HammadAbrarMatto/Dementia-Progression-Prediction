"""Subject-aligned parametric disease progression model (RPDPM-style).

The original notebook treated every *row* as its own subject, so the per-subject
time shift was meaningless. This implementation uses the real ``Subject ID``:

1. Population logistic trajectories ``f_m(DPS)`` are fitted for each z-scored biomarker.
2. Each subject gets a time shift ``alpha_s`` so that ``DPS = Age + alpha_s`` best aligns
   all of that subject's visits with the trajectories (L2-regularised, bounded).
3. Steps 1–2 alternate for a few iterations.
4. Stage thresholds on DPS are learned from the labelled training data; a softmax over
   distances to those thresholds gives class probabilities.

For a new subject, ``alpha`` is estimated from their own visit(s) — no labels needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin

from .data import SUBJECT
from .features import BIOMARKERS, fit_logistic, logistic


class SubjectAlignedRPDPM(BaseEstimator, ClassifierMixin):
    def __init__(self, biomarkers=BIOMARKERS, n_iter: int = 5, alpha_bound: float = 30.0,
                 alpha_l2: float = 0.002, temperature: float = 2.0):
        self.biomarkers = biomarkers
        self.n_iter = n_iter
        self.alpha_bound = alpha_bound
        self.alpha_l2 = alpha_l2
        self.temperature = temperature

    # ── helpers ─────────────────────────────────────────────────────────────
    def _z(self, X: pd.DataFrame) -> np.ndarray:
        cols = list(self.biomarkers)
        vals = X[cols].astype(float).fillna(self.medians_)
        return ((vals - self.mu_) / self.sd_).to_numpy()

    def _subject_alpha(self, age: np.ndarray, z: np.ndarray) -> float:
        def loss(a):
            pred = np.column_stack([logistic(age + a, *self.params_[i]) for i in range(z.shape[1])])
            return float(np.mean((z - pred) ** 2) + self.alpha_l2 * a * a)

        return minimize_scalar(loss, bounds=(-self.alpha_bound, self.alpha_bound), method="bounded").x

    def _alphas(self, X: pd.DataFrame) -> np.ndarray:
        z, age = self._z(X), X["Age"].to_numpy(float)
        subj = X[SUBJECT].to_numpy() if SUBJECT in X else np.arange(len(X))
        alpha = np.zeros(len(X))
        for s in pd.unique(subj):
            idx = subj == s
            alpha[idx] = self._subject_alpha(age[idx], z[idx])
        return alpha

    # ── sklearn API ─────────────────────────────────────────────────────────
    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        cols = list(self.biomarkers)
        self.classes_ = np.unique(y)
        self.medians_ = X[cols].median()
        filled = X[cols].astype(float).fillna(self.medians_)
        self.mu_, self.sd_ = filled.mean(), filled.std().replace(0, 1)

        z, age = self._z(X), X["Age"].to_numpy(float)
        alpha = np.zeros(len(X))
        for _ in range(self.n_iter):
            dps = age + alpha
            self.params_ = [fit_logistic(dps, z[:, i]) for i in range(z.shape[1])]
            alpha = self._alphas(X)
        self.train_dps_ = age + alpha

        # ordinal thresholds between consecutive stages on the DPS axis
        centers = np.array([np.median(self.train_dps_[y == c]) for c in self.classes_])
        order = np.argsort(centers)
        self.centers_ = np.maximum.accumulate(centers[order])[np.argsort(order)]
        return self

    def disease_progression_score(self, X: pd.DataFrame) -> np.ndarray:
        return X["Age"].to_numpy(float) + self._alphas(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        dps = self.disease_progression_score(X)
        logits = -np.abs(dps[:, None] - self.centers_[None, :]) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
