"""Inference helpers: load the trained model, predict a patient, simulate progression."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, PROJECT_ROOT, STAGE_LABELS, SUBJECT

MODEL_PATH = PROJECT_ROOT / "models" / "dementia_model.joblib"


def load_bundle(path: str | Path = MODEL_PATH) -> dict:
    """Bundle = {"model", "name", "cv_summary", "annual_change", "trained_on"}."""
    return joblib.load(path)


def to_frame(patient: dict) -> pd.DataFrame:
    row = {k: patient.get(k, np.nan) for k in FEATURES}
    row[SUBJECT] = patient.get(SUBJECT, "NEW_PATIENT")
    return pd.DataFrame([row])


def predict_patient(model, patient: dict) -> dict:
    prob = model.predict_proba(to_frame(patient))[0]
    stage = int(np.argmax(prob))
    return {"stage": stage, "label": STAGE_LABELS[stage],
            "probabilities": {STAGE_LABELS[i]: float(p) for i, p in enumerate(prob)}}


def simulate_progression(model, patient: dict, annual_change: pd.DataFrame, years: int = 5,
                         stage_for_rates: int | None = None) -> pd.DataFrame:
    """Project MMSE and nWBV forward with the *median observed* yearly change for patients
    who started in the same stage, then re-classify each year.

    ``annual_change`` comes from :func:`dementia.data.annual_change_by_stage`.
    """
    base = dict(patient)
    if stage_for_rates is None:
        stage_for_rates = predict_patient(model, base)["stage"]
    rates = annual_change.loc[min(stage_for_rates, annual_change.index.max())]
    rows = []
    for t in range(years + 1):
        p = dict(base)
        p["Age"] = base["Age"] + t
        p["Visit"] = base.get("Visit", 1) + t
        p["MMSE"] = float(np.clip(base["MMSE"] + rates["MMSE"] * t, 0, 30))
        p["nWBV"] = float(base["nWBV"] + rates["nWBV"] * t)
        pred = predict_patient(model, p)
        rows.append({"Year": t, "Age": p["Age"], "MMSE": round(p["MMSE"], 1), "nWBV": round(p["nWBV"], 4),
                     "Predicted stage": pred["label"],
                     **{f"P({k})": round(v, 3) for k, v in pred["probabilities"].items()}})
    return pd.DataFrame(rows)
