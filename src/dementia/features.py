"""Feature engineering as scikit-learn transformers (fit on training folds only)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit
from sklearn.base import BaseEstimator, TransformerMixin

from .data import FEATURES

BIOMARKERS = ("MMSE", "nWBV")


def logistic(t, A, k, t0, C):
    return A / (1.0 + np.exp(-k * (t - t0))) + C


def fit_logistic(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit a (decreasing) logistic trajectory; falls back to a flat curve if the fit fails."""
    p0 = [float(np.ptp(y)) or 1.0, -0.15, float(np.mean(t)), float(np.min(y))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        try:
            popt, _ = curve_fit(logistic, t, y, p0=p0, maxfev=20000, method="trf")
            return popt
        except (RuntimeError, ValueError):
            return np.array([0.0, 0.0, float(np.mean(t)), float(np.mean(y))])


class ColumnSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns=tuple(FEATURES)):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.columns)]


class MedianImputer(BaseEstimator, TransformerMixin):
    """DataFrame-preserving median imputation."""

    def fit(self, X, y=None):
        self.medians_ = X.median(numeric_only=True)
        return self

    def transform(self, X):
        return X.fillna(self.medians_)


class RPDPMFeatures(BaseEstimator, TransformerMixin):
    """Hybrid-RPDPM feature engineering.

    Fits population logistic trajectories of each biomarker against age and adds the
    expected value, deviation and relative deviation for every visit, plus clinically
    motivated interaction terms (brain–cognition index, cognitive reserve, atrophy risk).
    """

    def __init__(self, biomarkers=BIOMARKERS):
        self.biomarkers = biomarkers

    def fit(self, X: pd.DataFrame, y=None):
        self.params_ = {m: fit_logistic(X["Age"].to_numpy(float), X[m].to_numpy(float)) for m in self.biomarkers}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        age = X["Age"].to_numpy(float)
        for m, p in self.params_.items():
            expected = logistic(age, *p)
            dev = X[m].to_numpy(float) - expected
            out[f"{m}_expected"] = expected
            out[f"{m}_dev"] = dev
            out[f"{m}_rel_dev"] = dev / (np.abs(expected) + 1e-5)
        out["brain_cognition_index"] = X["MMSE"] * X["nWBV"]
        out["cognitive_reserve"] = X["EDUC"] * X["MMSE"]
        out["atrophy_risk"] = X["Age"] / (X["nWBV"] + 1e-4)
        out["mmse_per_age"] = X["MMSE"] / (X["Age"] + 1)
        return out
