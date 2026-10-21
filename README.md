# 🧠 Dementia Progression Prediction
### OASIS-2 longitudinal MRI · Hybrid RPDPM vs. classical ML · leakage-free evaluation

[![CI](https://github.com/HammadAbrarMatto/Dementia-Progression-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/HammadAbrarMatto/Dementia-Progression-Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-orange)

Predicts a patient's dementia stage (**No Dementia / Very Mild / Dementia**) from clinical and MRI features, and projects how that stage may change over the coming years. It compares a **Robust Parametric Disease Progression Model (RPDPM)**, a **Hybrid RPDPM** (RPDPM-derived features plus a classifier) and six classical ML models.

---

## ⚠️ v2: evaluated the way a model would be used, on unseen patients

The v1 notebooks oversampled the whole dataset and **then** split it randomly by row. In that setup:

| | v1 test set |
|---|---|
| Test rows that were exact copies of a training row | **55 %** |
| Test rows whose patient also appeared in training | **94 %** |

As a result, v1 accuracy (~82–93 %) mostly measured memorisation. v2 makes three changes:

* **StratifiedGroupKFold by `Subject ID`**, so no patient appears in both train and test (5 folds × 3 repeats).
* All imputation, RPDPM curve fitting, scaling and **oversampling happen inside the training fold**, as part of the `imblearn` pipelines.
* Results are reported as balanced accuracy, macro-F1 and macro ROC-AUC (mean ± std), not only accuracy.

### Results (unseen patients)

| Model | Accuracy | Balanced acc. | Macro F1 | Macro AUC | v1-style accuracy |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.687 ± 0.054 | 0.626 ± 0.070 | 0.603 ± 0.075 | **0.840 ± 0.032** | 0.637 |
| **Hybrid RPDPM + LogReg** | **0.690 ± 0.056** | 0.631 ± 0.079 | 0.608 ± 0.080 | 0.836 ± 0.043 | 0.661 |
| Random Forest | 0.687 ± 0.056 | **0.632 ± 0.068** | **0.630 ± 0.059** | 0.804 ± 0.049 | 0.935 |
| Hybrid RPDPM + XGBoost | 0.658 ± 0.056 | 0.589 ± 0.074 | 0.585 ± 0.071 | 0.804 ± 0.048 | 0.903 |
| XGBoost | 0.677 ± 0.051 | 0.611 ± 0.049 | 0.608 ± 0.052 | 0.796 ± 0.039 | 0.895 |
| SVM (RBF) | 0.616 ± 0.052 | 0.530 ± 0.060 | 0.533 ± 0.063 | 0.788 ± 0.043 | 0.839 |
| HistGradientBoosting | 0.657 ± 0.058 | 0.596 ± 0.056 | 0.598 ± 0.060 | 0.783 ± 0.043 | 0.927 |
| Subject-aligned RPDPM (unsupervised) | 0.513 ± 0.048 | 0.522 ± 0.061 | 0.445 ± 0.051 | 0.678 ± 0.056 | 0.573 |

What the results show:
* Tree ensembles lose 25–30 accuracy points once memorisation is removed. Linear models barely change, and they turn out to be the best on new patients.
* RPDPM features help XGBoost slightly (AUC 0.796 → 0.804). With a linear classifier they perform on par with the plain model.
* **Very Mild (CDR 0.5)** is the hard class, because it lies between the other two on every biomarker.

<p align="center">
  <img src="reports/figures/leakage_effect.png" width="48%">
  <img src="reports/figures/model_comparison.png" width="48%">
</p>
<p align="center">
  <img src="reports/figures/rpdpm_trajectories.png" width="80%">
</p>

Full report: [`reports/results.md`](reports/results.md) · walkthrough: [`notebooks/05_leakage_free_evaluation.ipynb`](notebooks/05_leakage_free_evaluation.ipynb)

---

## ✨ Other upgrades in v2

* **Subject-aligned RPDPM.** v1 gave every row its own "subject", so the per-subject time shift α did nothing. The new model learns one shift per real patient, alternating with the population logistic-trajectory fit, and uses ordinal stage thresholds on the disease-progression score.
* **Data-driven progression simulation.** v1 used hard-coded decline rates (−1 MMSE per visit). v2 uses the **median yearly change observed in OASIS** for patients who started in the same stage.
* **Reusable package** (`src/dementia`) with sklearn-compatible transformers, a CLI that regenerates every number and figure, and an interactive **Streamlit app**.
* Tests and CI. The data and notebooks now live in their own folders.

---

## 📁 Project structure

```
Dementia-Progression-Prediction/
├── data/raw/                       # OASIS longitudinal + cross-sectional CSVs
├── notebooks/
│   ├── 01_xgboost_baseline.ipynb           # original EDA + XGBoost
│   ├── 02_rpdpm_vs_ml.ipynb                # original RPDPM experiment
│   ├── 03_hybrid_rpdpm.ipynb               # original hybrid model
│   ├── 04_hybrid_rpdpm_synthetic_young.ipynb
│   └── 05_leakage_free_evaluation.ipynb    # v2 evaluation
├── src/dementia/
│   ├── data.py         # loading, labels, yearly-change estimates
│   ├── features.py     # RPDPM feature transformer
│   ├── rpdpm.py        # subject-aligned RPDPM classifier
│   ├── models.py       # model zoo (imblearn pipelines)
│   ├── evaluate.py     # grouped CV + v1 protocol for comparison
│   ├── predict.py      # inference + progression simulation
│   └── train.py        # benchmark → reports/ + models/
├── app/streamlit_app.py
├── reports/            # results.md, metrics.json, figures/
└── tests/
```

---

## 🚀 Usage

```bash
pip install -r requirements.txt

python -m dementia.train            # (from src/, or with PYTHONPATH=src) benchmark + save best model
streamlit run app/streamlit_app.py  # interactive predictor
pytest -q                           # tests
```

On Windows PowerShell: `$env:PYTHONPATH="src"; python -m dementia.train`.

The app takes a patient's age, MMSE, brain volume and other inputs, and shows stage probabilities plus a 1–10-year projection of MMSE, nWBV and stage probabilities.

---

## 📊 Dataset

**OASIS-2 Longitudinal MRI**: 373 visits from 150 subjects aged 60–98, each with 2–5 visits.

| Feature | Description |
|---|---|
| `Age`, `M/F`, `EDUC`, `SES` | demographics |
| `MMSE` | Mini-Mental State Examination (0–30) |
| `eTIV`, `nWBV`, `ASF` | estimated intracranial volume, normalised whole-brain volume, atlas scaling factor |
| `CDR` | Clinical Dementia Rating → target (0 / 0.5 / ≥1) |

Source: [OASIS Brains](https://www.oasis-brains.org/) · [Kaggle mirror](https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers)

> Research and education only. This is not a diagnostic tool.

## Citation

Marcus, D.S., et al. (2010). *Open Access Series of Imaging Studies (OASIS): Longitudinal MRI data in nondemented and demented older adults.* Journal of Cognitive Neuroscience, 22(12), 2677–2684.
