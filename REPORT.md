# Chronic Kidney Disease Prediction from Routine Clinical and Laboratory Measurements

## 1. Title

**Chronic Kidney Disease Prediction from Routine Clinical and Laboratory Measurements — Repeated Cross-Validation of Four Machine Learning Models on 400 Patients**

## 2. Abstract

This project predicts chronic kidney disease (CKD) from 24 routine clinical and laboratory measurements for 400 patients (250 CKD, 150 not CKD). The file was first audited for leakage before any model was trained: the record identifier tracks the label almost perfectly (correlation −0.8385) because the file is sorted — the first 250 rows are CKD and the last 150 are not CKD — so the identifier was dropped and never used as a feature. Missingness is heavy and non-random (1,012 of 10,000 cells, 10.12%), so it was treated as information rather than noise: a per-patient missing-value count was added as a feature. Three clinically grounded features were engineered — an eGFR estimate from serum creatinine and age, a blood-urea-to-creatinine ratio, and the missing-value count. Four models (Logistic Regression, Random Forest, Gradient Boosting, XGBoost) were compared with repeated stratified 5-fold cross-validation (3 repeats, 15 folds) on the full data and on a held-out test set of 80 patients. **Headline result: repeated cross-validated accuracy 0.99** (Logistic Regression 0.9900 ± 0.0131; Random Forest 0.9900 ± 0.0094). On the 80-patient held-out test set every model scored 1.0 on accuracy, precision, recall, F1 and ROC-AUC — a perfect score on only 80 patients, so it is reported here as a secondary result, never as the headline. The train–test gap is 0.0 and the quality-gate verdict is "ok": no overfitting detected. A final check on the first 3 test patients was 3/3 correct.

**Important note on scope:** this project uses the same 400-row `kidney_disease.csv` file as the earlier CKD project (topic 09). The two projects are two analyses of one dataset, not two independent results — the numbers here must not be counted twice as independent evidence.

## 3. Gap

Three problems in this data make a naive "train a model and report accuracy" approach misleading, and each one had to be handled before modelling:

1. **A sorted-file leak.** The record identifier `id` correlates −0.8385 with the label, and the file contains exactly one class change — at row 250. The first 250 rows are all CKD, the last 150 are all not CKD. Any model allowed to see the identifier (or any feature that encodes row order) would appear perfect for the wrong reason. The identifier was dropped.
2. **Non-random missingness.** 1,012 of 10,000 cells are missing (10.12%). Red blood cell status is missing for 38% of patients, red cell count for 32.75%, white cell count for 26.5%. A patient with many unrecorded tests is clinically different from a patient with a full panel, so deleting incomplete rows or silently imputing would throw away signal. Missingness was kept as a feature instead.
3. **A near-ceiling dataset.** Single markers already separate the classes almost perfectly in this file: haemoglobin alone has AUC 0.969, packed cell volume 0.952, and albumin ≥ 1, hypertension = yes, diabetes = yes and specific gravity ≤ 1.015 each identify a subgroup that is 100% CKD (n = 155, 147, 137 and 166 respectively). When the signal is this strong, the honest contribution is not a bigger accuracy number — it is proving the number survives honest validation: repeated cross-validation, multiple random splits, and a train/test quality gate.

## 4. Innovation

- **Leak audit before modelling.** The identifier–label correlation, the single class change at row 250, and the per-decile CKD rate (1.0 for the first six deciles, 0.0 for the last three) were measured and reported, and the identifier was removed. Most CKD notebooks train on this file without ever checking row order.
- **Missingness as a feature.** A per-patient `missing_count` feature was engineered. It correlates +0.468 with CKD and ranks among the top 12 most important features in both tree models — evidence that which tests were ordered carries diagnostic signal.
- **Clinically grounded features.** An eGFR proxy was computed from serum creatinine and age using the CKD-EPI 2021 creatinine equation form, and a blood-urea-to-creatinine ratio (`bu_sc_ratio`) was added. The eGFR proxy correlates −0.694 with CKD and is the third most important Random Forest feature (importance 0.098).
- **Honest headline discipline.** The headline is the repeated cross-validated accuracy of 0.99 (15 folds), not the perfect 1.0 on the 80-patient test set. A 10-seed stability check and a quality gate are reported alongside, so the reader can see exactly how much the small test set can move the number: one error changes test accuracy by 1.25 points.
- **A simple model wins.** Logistic Regression ties the best cross-validated accuracy (0.9900) and the best test ROC-AUC, beating two gradient-boosted ensembles — a reminder that on a strongly separable clinical table, an interpretable linear model is the right default.

## 5. Methodology

1. **Load and clean.** The 400 × 26 file was read; string columns were stripped of whitespace and tab artefacts and empty strings were converted to missing values; `pcv`, `wc` and `rc` were coerced to numeric. The target was mapped from `ckd`/`notckd` to 1/0 (0 unmapped rows). `id` and the original label column were dropped, leaving 400 × 25 (24 features + target).
2. **Exploratory analysis.** Target distribution, per-column missingness, duplicate check (0 exact duplicates), descriptive statistics, per-class histograms of all 14 numeric features, single-feature AUC for every numeric feature, and exact subgroup CKD rates for albumin, hypertension, diabetes and specific gravity.
3. **Leak check.** Correlation of `id` with the target, position of the first class change, number of class changes in the file, and CKD rate by `id` decile.
4. **Feature engineering.** `egfr_proxy` (CKD-EPI 2021 creatinine equation form from serum creatinine and age), `bu_sc_ratio` (blood urea / serum creatinine), `missing_count` (missing values per patient). Final feature set: 27 columns (17 numeric, 10 categorical).
5. **Split.** Stratified 80/20 train/test split, `random_state=42`: 320 train, 80 test (50 CKD in test).
6. **Preprocessing pipeline.** Numeric: median imputation + standard scaling. Categorical: most-frequent imputation + one-hot encoding. Preprocessing is inside each model pipeline, so no information leaks from test to train.
7. **Models.** Logistic Regression (C = 1.0, max_iter = 1000), Random Forest (200 trees), Gradient Boosting, XGBoost (200 trees, max depth 3, learning rate 0.05, subsample 0.9, colsample 0.9).
8. **Validation.** Repeated stratified 5-fold cross-validation (3 repeats, 15 folds) on the full 400 patients, scoring accuracy, ROC-AUC and F1; held-out test evaluation; a 10-seed stability check on the best model; and a quality gate (train accuracy, CV accuracy, test accuracy, train–test gap, CV–test gap).
9. **Final check.** The best model (Logistic Regression) predicts the first 3 test patients and each prediction is compared with the true label.

## 6. Dataset

- **File:** `kidney_disease.csv` — 400 patients, 26 columns (24 measurements + record identifier + diagnosis label).
- **Target:** CKD in 250 patients (62.5%), not CKD in 150 patients (37.5%).
- **Features (24):** age, blood pressure, specific gravity, albumin, sugar, red blood cells, pus cell, pus cell clumps, bacteria, blood glucose random, blood urea, serum creatinine, sodium, potassium, haemoglobin, packed cell volume, white blood cell count, red blood cell count, hypertension, diabetes mellitus, coronary artery disease, appetite, pedal edema, anaemia.
- **Missing data:** 1,012 of 10,000 cells missing (10.12%). Worst columns: red blood cells 152 (38.0%), red blood cell count 131 (32.75%), white blood cell count 106 (26.5%), potassium 88, sodium 87, packed cell volume 71, pus cell 65, haemoglobin 52, sugar 49, specific gravity 47, albumin 46, blood glucose random 44, blood urea 19, serum creatinine 17, blood pressure 12, age 9, pus cell clumps 4, bacteria 4, hypertension 2, diabetes mellitus 2, coronary artery disease 2, appetite 1, pedal edema 1, anaemia 1.
- **Duplicates:** 0 exact duplicate rows.
- **Key descriptive statistics:** mean age 51.48 years (range 2–90); mean haemoglobin 12.53 g/dL; mean serum creatinine 3.07 mg/dL (range 0.4–76.0); mean eGFR proxy 64.88 mL/min/1.73m² (median 65.37, range 0.48–156.55, n = 374); mean blood-urea-to-creatinine ratio 30.26 (median 25.00, range 0.21–100.00, n = 380); mean missing values per patient 2.64 (median 1, max 13).
- **Same dataset as topic 09:** this file is byte-identical to the `kidney_disease.csv` used in the earlier CKD project (topic 09) — same 400 rows, same values. One dataset, two analyses, not two independent results.

![Missing values per column](figures/missing-values-per-column.png)

![Numeric feature distributions by class](figures/numeric-distributions-by-class.png)

![Correlation between numeric features](figures/correlation-heatmap.png)

## 7. Results

### 7.1 Headline

**Repeated cross-validated accuracy 0.99** — Logistic Regression 0.9900 ± 0.0131 and Random Forest 0.9900 ± 0.0094 over 15 folds (repeated stratified 5-fold CV, 3 repeats, n = 400). The held-out test accuracy of 1.0 on 80 patients is reported below as a secondary result only.

### 7.2 Repeated cross-validation (15 folds, full data, n = 400)

| Model | CV accuracy | CV accuracy std | CV ROC-AUC | CV F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.9900 | 0.0094 | 0.9999 | 0.9921 |
| Logistic Regression | 0.9900 | 0.0131 | 0.9998 | 0.9919 |
| Gradient Boosting | 0.9892 | 0.0077 | 0.9970 | 0.9914 |
| XGBoost | 0.9867 | 0.0116 | 0.9987 | 0.9894 |

### 7.3 Held-out test results (n = 80, never seen in training)

| Model | Train accuracy | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Random Forest | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Gradient Boosting | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| XGBoost | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

All four models score a perfect 1.0 on the 80-patient test set. With only 80 test patients, one error would move test accuracy by 1.25 points — the test score is a ceiling effect on a small, strongly separable sample, not a guarantee of real-world performance. The cross-validated 0.99 is the number to quote.

### 7.4 Classification report and confusion matrix — Logistic Regression (test, n = 80)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| not CKD (0) | 1.0000 | 1.0000 | 1.0000 | 30 |
| CKD (1) | 1.0000 | 1.0000 | 1.0000 | 50 |
| Accuracy | | | 1.0000 | 80 |
| Macro avg | 1.0000 | 1.0000 | 1.0000 | 80 |
| Weighted avg | 1.0000 | 1.0000 | 1.0000 | 80 |

Confusion matrix (rows = true, columns = predicted): 30 true not-CKD all predicted not CKD; 50 true CKD all predicted CKD; 0 errors.

![ROC curves on the held-out test set](figures/roc-curves-test-set.png)

![Confusion matrices for all four models](figures/confusion-matrices.png)

### 7.5 Single-feature separation (AUC, best direction)

| Feature | AUC | Direction |
|---|---:|---|
| Haemoglobin (hemo) | 0.969 | low → CKD |
| Packed cell volume (pcv) | 0.952 | low → CKD |
| Red blood cell count (rc) | 0.924 | low → CKD |
| Serum creatinine (sc) | 0.923 | high → CKD |
| Specific gravity (sg) | 0.921 | low → CKD |
| Albumin (al) | 0.871 | high → CKD |
| Sodium (sod) | 0.804 | low → CKD |
| Blood urea (bu) | 0.751 | high → CKD |
| Blood glucose random (bgr) | 0.747 | high → CKD |
| Blood pressure (bp) | 0.666 | high → CKD |
| Age | 0.665 | high → CKD |
| Sugar (su) | 0.648 | high → CKD |
| White blood cell count (wc) | 0.614 | high → CKD |
| Potassium (pot) | 0.509 | high → CKD |

### 7.6 Exact subgroup rules (checked on the cleaned data)

| Rule | CKD rate | n |
|---|---:|---:|
| Albumin ≥ 1 | 1.000 | 155 |
| Hypertension = yes | 1.000 | 147 |
| Diabetes mellitus = yes | 1.000 | 137 |
| Specific gravity ≤ 1.015 | 1.000 | 166 |
| Albumin = 0 | 0.271 | 199 |

### 7.7 Feature importance (top 12)

Random Forest — haemoglobin 0.191, packed cell volume 0.143, eGFR proxy 0.098, specific gravity 0.090, red blood cell count 0.088, serum creatinine 0.088, albumin 0.039, missing count 0.036, hypertension = yes 0.035, hypertension = no 0.028, diabetes = yes 0.026, blood-urea-to-creatinine ratio 0.024.

XGBoost — haemoglobin 0.258, packed cell volume 0.179, serum creatinine 0.110, specific gravity 0.110, albumin 0.078, red blood cell count 0.054, diabetes = no 0.049, hypertension = no 0.037, hypertension = yes 0.036, missing count 0.014, eGFR proxy 0.013, blood glucose random 0.011.

![Random Forest feature importance](figures/feature-importance-random-forest.png)

![XGBoost feature importance](figures/feature-importance-xgboost.png)

## 8. Validation

### 8.1 Quality gate (train / repeated CV / test)

| Model | Train accuracy | CV accuracy | CV std | Test accuracy | Train–test gap | CV–test gap |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.0 | 0.9900 | 0.0131 | 1.0 | 0.0 | −0.0100 |
| Random Forest | 1.0 | 0.9900 | 0.0094 | 1.0 | 0.0 | −0.0100 |
| Gradient Boosting | 1.0 | 0.9892 | 0.0077 | 1.0 | 0.0 | −0.0108 |
| XGBoost | 1.0 | 0.9867 | 0.0116 | 1.0 | 0.0 | −0.0133 |

### 8.2 Seed stability — Logistic Regression, test accuracy across seeds 0–9

Per seed: 0.9875, 0.9750, 0.9750, 0.9875, 1.0000, 0.9875, 1.0000, 0.9875, 1.0000, 1.0000. Mean 0.9900, standard deviation 0.0094, minimum 0.9750, maximum 1.0000. The 10-seed mean (0.9900) matches the repeated-CV accuracy (0.9900) exactly — the result does not depend on one lucky split.

### 8.3 Overfitting / underfitting verdict

**Verdict: ok — no overfitting detected.** Train accuracy is 1.0, repeated-CV accuracy is 0.99 and test accuracy is 1.0, so the train–test gap is 0.0 and the CV–test gap is −0.0100 for the best model. No model shows the train ≫ test pattern of overfitting, and none shows the low-train/low-test pattern of underfitting. One honest caveat: a train accuracy of 1.0 on all four models, together with the 100%-pure subgroup rules in Section 7.6, shows this dataset is nearly perfectly separable — the models are fitting a strong, simple signal, and the perfect test score on 80 patients should be read as a ceiling effect, not as proof of perfect real-world performance. The cross-validated 0.99 is the defensible number.

## 9. Final Prediction Demo + Verdict

Logistic Regression (the best model on test ROC-AUC) was applied to the first 3 patients of the held-out test set:

| Patient | Predicted | True | Verdict |
|---|---|---|---|
| 1 | not CKD | not CKD | CORRECT |
| 2 | CKD | CKD | CORRECT |
| 3 | CKD | CKD | CORRECT |

**Result: 3/3 correct.**

**Overall verdict:** the model is ready as a demonstration and analysis artefact. It is not a clinical tool: it was validated on 400 patients from a single file, the test set has only 80 patients, and the near-perfect separability of this file means the headline must stay at the cross-validated 0.99, not the test 1.0. Any clinical use would need external validation on a new, independently collected cohort.

## 10. Future Plan

1. **External validation.** Test the trained pipeline on a new, independently collected CKD cohort to check whether the 0.99 cross-validated accuracy holds outside this file.
2. **Calibration and thresholds.** Report calibrated probabilities and choose a decision threshold by clinical cost (a missed CKD case costs more than a false alarm), instead of the default 0.5.
3. **Fairness and subgroup checks.** The eGFR proxy uses the CKD-EPI 2021 creatinine equation form without a sex term because this file has no sex column; validate performance across sex, age bands and diabetes status once those fields are available.
4. **Missingness study.** Test whether the `missing_count` signal survives in a cohort with complete laboratory panels, or whether it is an artefact of how this file was collected.
5. **Simpler model check.** A rule-based model on albumin, specific gravity, haemoglobin and hypertension alone should be benchmarked against the full pipeline — if it matches, the simpler model is the better deployment candidate.
6. **Larger data.** Re-train on a larger multi-centre dataset so the test set is big enough that a single error moves accuracy by far less than 1.25 points.

## 11. References

1. Inker LA, Eneanya ND, Coresh J, et al. New creatinine- and cystatin C-based equations to estimate GFR without race. *New England Journal of Medicine*, 2021, 385:1737–1749. (CKD-EPI 2021 creatinine equation — the form used for the eGFR proxy feature.)
2. Kidney Disease: Improving Global Outcomes (KDIGO). Clinical Practice Guideline for the Evaluation and Management of Chronic Kidney Disease, 2024 update. (Clinical context: eGFR and albuminuria as the basis of CKD staging.)
3. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 2011, 12:2825–2830. (Logistic Regression, Random Forest, Gradient Boosting, cross-validation and metrics used in this project.)
4. Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. *Proceedings of KDD 2016*, 785–794. (XGBoost model used in this project.)

## 12. Reproducibility

- **Notebook:** `20-kidney-disease-github.ipynb` — 36 code cells, 0 markdown cells, 0 comments, 0 error outputs, executed end to end. The last cell is the final prediction check (3/3 correct).
- **Data file:** `kidney_disease.csv`, 400 rows × 26 columns, loaded from the project folder. The notebook tries local paths first and loads the local file.
- **Randomness:** every split and model uses fixed seeds — train/test split `random_state=42`, stratified; repeated CV `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`; Random Forest, Gradient Boosting and XGBoost all use `random_state=42`. Re-running the notebook end to end regenerates `results_summary.csv` with identical numbers.
- **Environment:** Python with pandas, NumPy, matplotlib, seaborn, scikit-learn and XGBoost.
- **Numbers in this report** come only from the notebook's stored outputs and `results_summary.csv` (Logistic Regression: train 1.0, CV 0.99 ± 0.0131, test 1.0, precision/recall/F1/ROC-AUC 1.0, test n = 80, train–test gap 0.0; Random Forest: same CV 0.99 ± 0.0094, test 1.0).
