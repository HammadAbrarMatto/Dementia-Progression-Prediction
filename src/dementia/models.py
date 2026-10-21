"""Model zoo. Every model is a full pipeline so preprocessing and oversampling
are re-fitted inside each training fold (no test-set leakage)."""

from __future__ import annotations

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .features import ColumnSelector, MedianImputer, RPDPMFeatures
from .rpdpm import SubjectAlignedRPDPM

SEED = 42


def _xgb(**kw) -> XGBClassifier:
    params = dict(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=2, reg_lambda=1.5, tree_method="hist", eval_metric="mlogloss",
                  random_state=SEED, n_jobs=1)
    params.update(kw)
    return XGBClassifier(**params)


def _pipe(clf, *, engineer: bool = False, scale: bool = False) -> Pipeline:
    steps = [("select", ColumnSelector()), ("impute", MedianImputer())]
    if engineer:
        steps.append(("rpdpm_features", RPDPMFeatures()))
    if scale:
        steps.append(("scale", StandardScaler().set_output(transform="pandas")))
    steps += [("oversample", RandomOverSampler(random_state=SEED)), ("clf", clf)]
    return Pipeline(steps)


def build_models() -> dict[str, object]:
    return {
        "Hybrid RPDPM + XGBoost": _pipe(_xgb(), engineer=True),
        "Hybrid RPDPM + LogReg": _pipe(LogisticRegression(max_iter=3000, C=0.3), engineer=True, scale=True),
        "XGBoost": _pipe(_xgb()),
        "Random Forest": _pipe(RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=SEED,
                                                      n_jobs=1)),
        "HistGradientBoosting": _pipe(HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                                                                     random_state=SEED)),
        "Logistic Regression": _pipe(LogisticRegression(max_iter=2000, C=0.5), scale=True),
        "SVM (RBF)": _pipe(SVC(probability=True, C=2.0, random_state=SEED), scale=True),
        "Subject-aligned RPDPM": SubjectAlignedRPDPM(),
    }
