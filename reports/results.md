# Results

Protocol: 3× repeated 5-fold **StratifiedGroupKFold by subject** (150 subjects, 373 visits). Oversampling and all feature fitting happen inside training folds only. `leaky_accuracy` reproduces the original notebooks (oversample → random split) for comparison.

| model                  | accuracy      | balanced_accuracy   | macro_f1      | macro_auc     |   leaky_accuracy |
|:-----------------------|:--------------|:--------------------|:--------------|:--------------|-----------------:|
| Logistic Regression    | 0.687 ± 0.054 | 0.626 ± 0.070       | 0.603 ± 0.075 | 0.840 ± 0.032 |            0.637 |
| Hybrid RPDPM + LogReg  | 0.690 ± 0.056 | 0.631 ± 0.079       | 0.608 ± 0.080 | 0.836 ± 0.043 |            0.661 |
| Random Forest          | 0.687 ± 0.056 | 0.632 ± 0.068       | 0.630 ± 0.059 | 0.804 ± 0.049 |            0.935 |
| Hybrid RPDPM + XGBoost | 0.658 ± 0.056 | 0.589 ± 0.074       | 0.585 ± 0.071 | 0.804 ± 0.048 |            0.903 |
| XGBoost                | 0.677 ± 0.051 | 0.611 ± 0.049       | 0.608 ± 0.052 | 0.796 ± 0.039 |            0.895 |
| SVM (RBF)              | 0.616 ± 0.052 | 0.530 ± 0.060       | 0.533 ± 0.063 | 0.788 ± 0.043 |            0.839 |
| HistGradientBoosting   | 0.657 ± 0.058 | 0.596 ± 0.056       | 0.598 ± 0.060 | 0.783 ± 0.043 |            0.927 |
| Subject-aligned RPDPM  | 0.513 ± 0.048 | 0.522 ± 0.061       | 0.445 ± 0.051 | 0.678 ± 0.056 |            0.573 |

**Selected model:** Logistic Regression (by macro_auc).

## Median yearly change by baseline stage (drives the progression simulation)

|   baseline_stage |    MMSE |    nWBV |   n_subjects |
|-----------------:|--------:|--------:|-------------:|
|                0 | -0      | -0.0041 |           85 |
|                1 | -0.3383 | -0.0052 |           51 |
|                2 | -0.4864 | -0.0069 |           13 |

## Top features of the selected model

|       |   importance |
|:------|-------------:|
| MMSE  |       1.5701 |
| nWBV  |       0.5034 |
| EDUC  |       0.4444 |
| Age   |       0.435  |
| SES   |       0.3682 |
| M/F   |       0.3457 |
| ASF   |       0.1541 |
| Visit |       0.1468 |
| eTIV  |       0.1178 |
