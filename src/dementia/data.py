"""Loading and labelling the OASIS-2 longitudinal dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "oasis_longitudinal.csv"

FEATURES = ["Visit", "Age", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF", "M/F"]
SUBJECT = "Subject ID"
TARGET = "Stage"
STAGE_LABELS = {0: "No Dementia", 1: "Very Mild", 2: "Dementia"}


def cdr_to_stage(cdr: float) -> int:
    """CDR 0 → 0, CDR 0.5 → 1, CDR ≥ 1 → 2 (mild + moderate merged; only 3 moderate cases)."""
    if cdr == 0:
        return 0
    if cdr == 0.5:
        return 1
    return 2


def load_longitudinal(path: str | Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["CDR"]).copy()
    df[TARGET] = df["CDR"].map(cdr_to_stage).astype(int)
    df["M/F"] = (df["M/F"].astype(str).str.upper() == "M").astype(int)  # M=1, F=0 (same as LabelEncoder)
    df["Years"] = df["MR Delay"] / 365.25
    return df.reset_index(drop=True)


def xy_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Model input keeps the subject id so subject-aware models can use it; others drop it."""
    X = df[[*FEATURES, SUBJECT]].copy()
    return X, df[TARGET].copy(), df[SUBJECT].copy()


def annual_change_by_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Median per-year change of MMSE and nWBV for subjects grouped by their *baseline* stage.

    Used to drive a data-driven progression simulation instead of hard-coded decline rates.
    """
    rows = []
    for _, g in df.sort_values("Years").groupby(SUBJECT):
        g = g.dropna(subset=["MMSE"])
        if len(g) < 2 or g["Years"].iloc[-1] - g["Years"].iloc[0] < 0.5:
            continue
        t = g["Years"].to_numpy()
        rows.append({
            "baseline_stage": int(g[TARGET].iloc[0]),
            "MMSE": np.polyfit(t, g["MMSE"].to_numpy(), 1)[0],
            "nWBV": np.polyfit(t, g["nWBV"].to_numpy(), 1)[0],
        })
    slopes = pd.DataFrame(rows)
    out = slopes.groupby("baseline_stage")[["MMSE", "nWBV"]].median()
    out["n_subjects"] = slopes.groupby("baseline_stage").size()
    return out
