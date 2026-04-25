# Dementia Progression Prediction
### OASIS Longitudinal MRI Dataset · Hybrid RPDPM vs Traditional ML

This project predicts dementia progression stage (No Dementia / Very Mild / Dementia) using clinical and brain MRI features from the OASIS Longitudinal dataset. It implements an authentic **Robust Parametric Disease Progression Model (RPDPM)** — with unsupervised temporal alignment and logistic biomarker trajectories — and benchmarks it against traditional supervised ML classifiers.

---

## Project Structure

```
dementia-progression-prediction/
├── DP_XGBOOST.ipynb                  # Baseline: XGBoost on OASIS longitudinal data
├── DP_RPDPM.ipynb                    # Real RPDPM vs 5 ML models (main experiment)
├── DP_HYBRID_RPDPM.ipynb             # Hybrid RPDPM + aggressive XGBoost tuning
├── DP_HYBRID_RPDPM_SYNTHETIC.ipynb   # OOD fix: synthetic young cohort injection
├── oasis_longitudinal.csv            # Primary dataset (373 samples, 15 features)
└── oasis_cross-sectional.csv         # Cross-sectional reference data
```

---

## Notebooks (Run in Order)

| # | Notebook | Description |
|---|----------|-------------|
| 1 | `DP_XGBOOST.ipynb` | Baseline model — data loading, EDA, class balancing, XGBoost classifier |
| 2 | `DP_RPDPM.ipynb` | Core experiment — authentic RPDPM with logistic biomarker curves vs Random Forest, Gradient Boosting, SVM, Logistic Regression, XGBoost |
| 3 | `DP_HYBRID_RPDPM.ipynb` | Hybrid RPDPM — RPDPM feature engineering (22 features) fed into a tuned XGBoost; includes 5-visit progression forecast |
| 4 | `DP_HYBRID_RPDPM_SYNTHETIC.ipynb` | OOD fix — injects a synthetic healthy young cohort (ages 40–58) + SMOTE to correct false positives in younger patients |

---

## Dataset

**OASIS Longitudinal MRI** — 373 observations across 150 subjects, collected over multiple visits.

| Feature | Description |
|---------|-------------|
| `Age` | Subject age |
| `EDUC` | Years of education |
| `SES` | Socioeconomic status |
| `MMSE` | Mini-Mental State Examination score |
| `CDR` | Clinical Dementia Rating (target variable) |
| `eTIV` | Estimated Total Intracranial Volume |
| `nWBV` | Normalized Whole Brain Volume |
| `ASF` | Atlas Scaling Factor |

**Source:** [OASIS Brains](https://www.oasis-brains.org/) / [Kaggle Mirror](https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers)

> The CSV files are included in this repo for convenience. Please cite OASIS if you use this data in research.

---

## Models

- **RPDPM** — Robust Parametric Disease Progression Model (logistic curve fitting on MMSE & nWBV biomarkers with unsupervised temporal alignment)
- **Hybrid RPDPM** — RPDPM-engineered features (deviations, expected trajectories, interaction terms) + XGBoost classifier
- **XGBoost**, **Random Forest**, **Gradient Boosting**, **SVM**, **Logistic Regression** — baseline comparisons

### Key Results (`DP_HYBRID_RPDPM.ipynb`)

| Model | Accuracy | AUC |
|-------|----------|-----|
| Random Forest | 82.43% | 0.969 |
| XGBoost | 82.43% | 0.963 |
| Gradient Boosting | 82.43% | 0.945 |
| **Hybrid RPDPM** | **81.08%** | **0.947** |
| Logistic Regression | 62.16% | 0.822 |
| SVM | 27.03% | 0.563 |

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

> Tested on Python 3.10+

---

## Citation

Marcus, D.S., et al. (2010). *Open Access Series of Imaging Studies (OASIS): Longitudinal MRI data in nondemented and demented older adults.* Journal of Cognitive Neuroscience, 22(12), 2677–2684.
