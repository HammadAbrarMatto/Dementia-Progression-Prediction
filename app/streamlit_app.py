"""Interactive demo: stage prediction + data-driven progression simulation.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dementia.data import STAGE_LABELS, annual_change_by_stage, load_longitudinal, xy_groups  # noqa: E402
from dementia.predict import MODEL_PATH, load_bundle, predict_patient, simulate_progression  # noqa: E402

st.set_page_config(page_title="Dementia Progression", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def get_bundle() -> dict:
    if MODEL_PATH.exists():
        return load_bundle()
    # First run: train the default model in a few seconds
    from dementia.models import build_models

    df = load_longitudinal()
    X, y, _ = xy_groups(df)
    name = "Hybrid RPDPM + LogReg"
    return {"model": build_models()[name].fit(X, y), "name": name, "cv": {},
            "annual_change": annual_change_by_stage(df), "trained_on": "on startup"}


@st.cache_data
def cohort() -> pd.DataFrame:
    return load_longitudinal()


bundle = get_bundle()
model, annual = bundle["model"], bundle["annual_change"]
df = cohort()

st.title("🧠 Dementia Progression Predictor")
st.caption(f"OASIS-2 longitudinal MRI · model: **{bundle['name']}** · research demo — not a diagnostic tool")
if bundle.get("cv"):
    cv = bundle["cv"]
    c = st.columns(4)
    c[0].metric("CV accuracy", f"{cv['accuracy']:.2f}")
    c[1].metric("Balanced accuracy", f"{cv['balanced_accuracy']:.2f}")
    c[2].metric("Macro F1", f"{cv['macro_f1']:.2f}")
    c[3].metric("Macro AUC", f"{cv['macro_auc']:.2f}")
    st.caption("Subject-grouped cross-validation (no patient appears in both train and test).")

with st.sidebar:
    st.header("Patient")
    patient = {
        "Age": st.slider("Age", 55, 98, 75),
        "M/F": 1 if st.radio("Sex", ["Female", "Male"], horizontal=True) == "Male" else 0,
        "EDUC": st.slider("Years of education", 6, 23, 14),
        "SES": st.slider("Socio-economic status (1 = highest)", 1, 5, 2),
        "MMSE": st.slider("MMSE score", 4, 30, 27),
        "eTIV": st.slider("eTIV (cm³)", 1100, 2000, 1480, step=10),
        "nWBV": st.slider("nWBV", 0.640, 0.840, 0.735, step=0.001, format="%.3f"),
        "ASF": st.slider("ASF", 0.85, 1.60, 1.18, step=0.01),
        "Visit": st.number_input("Visit number", 1, 5, 1),
    }
    years = st.slider("Simulate years ahead", 1, 10, 5)
    if patient["Age"] < 60:
        st.warning("OASIS-2 contains only patients aged 60+; predictions below that age are extrapolation.")

pred = predict_patient(model, patient)
col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("Current stage")
    st.markdown(f"### {pred['label']}")
    probs = pd.Series(pred["probabilities"], name="probability")
    st.bar_chart(probs, horizontal=True)

with col2:
    st.subheader(f"{years}-year projection")
    rate_stage = st.radio("Decline rate based on patients who started as", list(STAGE_LABELS.values()),
                          index=pred["stage"], horizontal=True)
    stage_idx = list(STAGE_LABELS.values()).index(rate_stage)
    sim = simulate_progression(model, patient, annual, years=years, stage_for_rates=stage_idx)
    prob_cols = [c for c in sim.columns if c.startswith("P(")]
    st.line_chart(sim.set_index("Year")[prob_cols])
    st.dataframe(sim, hide_index=True, width="stretch")
    r = annual.loc[stage_idx]
    st.caption(f"Median observed change per year: MMSE {r['MMSE']:+.2f}, nWBV {r['nWBV']:+.4f} "
               f"(n = {int(r['n_subjects'])} subjects).")

st.divider()
st.subheader("Where this patient sits in the cohort")
c1, c2 = st.columns(2)
for col, feat in ((c1, "MMSE"), (c2, "nWBV")):
    with col:
        tbl = df.groupby("Stage")[feat].describe()[["25%", "50%", "75%"]]
        tbl.index = [STAGE_LABELS[i] for i in tbl.index]
        st.markdown(f"**{feat}** — patient: `{patient[feat]}`")
        st.dataframe(tbl.round(3), width="stretch")
