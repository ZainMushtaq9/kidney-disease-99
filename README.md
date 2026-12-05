# Chronic Kidney Disease Prediction

Predicting chronic kidney disease (CKD) from 24 routine clinical and laboratory measurements for 400 patients (250 CKD, 150 not CKD).

## Headline result

**Repeated cross-validated accuracy: 0.99** — Logistic Regression 0.9900 ± 0.0131 and Random Forest 0.9900 ± 0.0094 over 15 folds (repeated stratified 5-fold CV, 3 repeats, n = 400).

On the 80-patient held-out test set every model scored 1.0 on accuracy, precision, recall, F1 and ROC-AUC. That is a perfect score on only 80 patients — one error would move test accuracy by 1.25 points — so the test 1.0 is a secondary result here, not the headline. The cross-validated 0.99 is the number to quote.

## What this project does differently

- **Leak audit first.** The record identifier tracks the label almost perfectly (correlation −0.8385) because the file is sorted — the first 250 rows are CKD, the last 150 are not CKD. The identifier was dropped before any modelling.
- **Missingness as a feature.** 1,012 of 10,000 cells are missing (10.12%), and it is not random: red blood cell status is missing for 38% of patients. A per-patient missing-value count was added as a feature — it correlates +0.468 with CKD.
- **Clinically grounded features.** An eGFR estimate from serum creatinine and age (CKD-EPI 2021 equation form) and a blood-urea-to-creatinine ratio were engineered. The eGFR proxy is the third most important Random Forest feature.
- **Honest validation.** Repeated CV, a 10-seed stability check (mean 0.9900, min 0.9750, max 1.0000) and a train/CV/test quality gate. Train–test gap is 0.0; verdict: no overfitting detected.

## Results

### Repeated cross-validation (15 folds, n = 400)

| Model | CV accuracy | CV std | CV ROC-AUC | CV F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.9900 | 0.0094 | 0.9999 | 0.9921 |
| Logistic Regression | 0.9900 | 0.0131 | 0.9998 | 0.9919 |
| Gradient Boosting | 0.9892 | 0.0077 | 0.9970 | 0.9914 |
| XGBoost | 0.9867 | 0.0116 | 0.9987 | 0.9894 |

### Held-out test (n = 80)

| Model | Train accuracy | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Random Forest | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Gradient Boosting | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| XGBoost | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

### Strongest single markers

Haemoglobin alone separates the classes with AUC 0.969, packed cell volume 0.952, red blood cell count 0.924, serum creatinine 0.923 and specific gravity 0.921. Albumin ≥ 1, hypertension = yes, diabetes = yes and specific gravity ≤ 1.015 each identify a subgroup that is 100% CKD in this file.

### Final prediction demo

Logistic Regression on the first 3 test patients: **3/3 correct** (patient 1: predicted not CKD, true not CKD; patient 2: predicted CKD, true CKD; patient 3: predicted CKD, true CKD).

## Graphs

![Missing values per column](figures/missing-values-per-column.png)

![Numeric feature distributions by class](figures/numeric-distributions-by-class.png)

![Correlation between numeric features](figures/correlation-heatmap.png)

![ROC curves on the held-out test set](figures/roc-curves-test-set.png)

![Confusion matrices for all four models](figures/confusion-matrices.png)

![Random Forest feature importance](figures/feature-importance-random-forest.png)

![XGBoost feature importance](figures/feature-importance-xgboost.png)

## Files

- `20-kidney-disease-github.ipynb` — the full analysis: 36 code cells, executed end to end, with all outputs stored.
- `REPORT.md` — the full write-up: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references and reproducibility.
- `figures/` — the 7 charts from the notebook.

## Reproducibility

Run the notebook end to end — it regenerates `results_summary.csv` with identical numbers. Fixed seeds throughout: train/test split `random_state=42` (stratified, 320 train / 80 test), repeated CV `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`, all tree models `random_state=42`.

## Scope note

This project analyses the same 400-row `kidney_disease.csv` file as the earlier CKD project (topic 09). The two projects are two analyses of one dataset — not two independent results — so the numbers must not be counted twice as independent evidence. This is a demonstration and analysis artefact, not a clinical tool: it was validated on 400 patients from a single file and needs external validation on a new cohort before any clinical use.
