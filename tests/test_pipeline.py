from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from dementia.data import FEATURES, SUBJECT, annual_change_by_stage, cdr_to_stage, load_longitudinal, xy_groups
from dementia.evaluate import leakage_free_cv
from dementia.features import RPDPMFeatures, fit_logistic, logistic
from dementia.models import build_models
from dementia.predict import predict_patient, simulate_progression
from dementia.rpdpm import SubjectAlignedRPDPM

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def df():
    return load_longitudinal()


def test_stage_mapping():
    assert [cdr_to_stage(c) for c in (0, 0.5, 1, 2)] == [0, 1, 2, 2]


def test_load(df):
    assert len(df) == 373 and df[SUBJECT].nunique() == 150
    assert set(df["Stage"]) == {0, 1, 2}
    assert set(df["M/F"]) == {0, 1}


def test_group_folds_never_share_subjects(df):
    X, y, g = xy_groups(df)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        assert not set(g.iloc[tr]) & set(g.iloc[te])


def test_logistic_fit_recovers_curve():
    t = np.linspace(50, 100, 200)
    y = logistic(t, 10, -0.2, 75, 20)
    assert np.allclose(logistic(t, *fit_logistic(t, y)), y, atol=0.05)


def test_rpdpm_features_fit_on_train_only(df):
    X = df[FEATURES].fillna(df[FEATURES].median())
    tf = RPDPMFeatures().fit(X.iloc[:200])
    out = tf.transform(X.iloc[200:])
    assert {"MMSE_dev", "nWBV_expected", "cognitive_reserve"} <= set(out.columns)
    assert len(out) == len(X) - 200 and not out.isna().any().any()


def test_every_model_fits_and_predicts(df):
    X, y, _ = xy_groups(df)
    for name, model in build_models().items():
        prob = model.fit(X, y).predict_proba(X.head(7))
        assert prob.shape == (7, 3), name
        assert np.allclose(prob.sum(1), 1), name


def test_subject_aligned_rpdpm_orders_stages(df):
    X, y, _ = xy_groups(df)
    m = SubjectAlignedRPDPM().fit(X, y)
    assert np.all(np.diff(m.centers_) >= 0)
    dps = pd.Series(m.train_dps_).groupby(y.to_numpy()).median()
    assert dps[0] <= dps[2]


def test_leakage_free_cv_runs(df):
    X, y, g = xy_groups(df)
    fs, pred, prob = leakage_free_cv(build_models()["Logistic Regression"], X, y, g, n_splits=3, n_repeats=1)
    assert len(fs) == 3 and (pred >= 0).all()
    assert 0.5 < fs["macro_auc"].mean() <= 1


def test_simulation_monotone_decline(df):
    X, y, _ = xy_groups(df)
    model = build_models()["Logistic Regression"].fit(X, y)
    annual = annual_change_by_stage(df)
    patient = {"Visit": 1, "Age": 75, "EDUC": 12, "SES": 2, "MMSE": 26, "eTIV": 1480, "nWBV": 0.74, "ASF": 1.15,
               "M/F": 0}
    assert predict_patient(model, patient)["label"] in {"No Dementia", "Very Mild", "Dementia"}
    sim = simulate_progression(model, patient, annual, years=4, stage_for_rates=1)
    assert len(sim) == 5
    assert sim["MMSE"].is_monotonic_decreasing and sim["nWBV"].is_monotonic_decreasing
