# Kidney Disease — Accuracy (Chronic Kidney Disease)
## Complete Report
**Notebook:** `kidney-disease-99.ipynb` (46 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42
**What changed in this rebuild (29 November 2026):**
training and results are identical to the checked baseline — same split
(seed 42), same preprocessing values, same single model (Logistic
Regression). Only the variable names were renamed consistently throughout
the notebook, 30 EDA cells (EDA 1–30) were added, and a validation audit
was added (leak-free pipeline, drop-`id` comparison, repeated-seed
stability). No new models were added and nothing in the training pipeline
was changed.
**No-markdown rebuild (user rule):** the notebook is 46 code cells only
(0 markdown cells), each EDA code cell starting with a short
`print("EDA N")` line. It was executed end-to-end and the results are the
verified numbers in Section 5 (baseline test accuracy 0.9875, 4-fold CV
mean 0.9938).
**Two compatibility fixes were unavoidable (same values, working form):**
the code as written does not run on the current environment
(pandas 3.1.1, scikit-learn 1.9.1). Its chained `inplace=True` cleaning
calls are no-ops under pandas Copy-on-Write, so the tab artefacts
(`"ckd\t"`, `"\t?"`) were never cleaned and `MinMaxScaler` failed with
`could not convert string to float: '\t?'`; and the target stayed
`object` dtype after `replace`, which scikit-learn 1.9 rejects. The
notebook uses the identical cleaning values in assignment form
(`prep_df[col] = prep_df[col].replace(...)`) plus `.astype(int)` on the
target. The pipeline logic, the split and the model are unchanged. See
Section 1 for the verbatim-failure evidence.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Chronic Kidney Disease (`data`) |
| Models | Logistic Regression only (`LogisticRegression()` defaults), 4-fold CV on the training set |
**Important note on the file:** The downloaded source `.ipynb` contains
**24 code cells, 4 markdown cells and 0 stored outputs** (all execution counts
are empty). That means **no accuracy, classification report or other result
file to copy. The "99%" lives only in the notebook's title
("kidney disease 99% Accuracy"). Section 5 therefore lists the claim as
"title claim only, not recorded in the file" and compares it with the numbers
produced by running the code. Nothing in this report is copied from a claim
that does not exist in the file.
What the code does (by cell number in the downloaded file):
- **Cells 0–1:** imports (pandas, numpy, matplotlib, seaborn, scikit-learn); loads `data`.
- **Cells 2–5:** `head()`, columns, `info()`, `describe()`.
- **Cell 6:** defines the numeric / categorical column lists.
- **Cell 7:** one histogram per column.
- **Cells 9–14:** missing-value count; cleaning of tab artefacts; mode fill for categorical columns; mean fill for numeric columns; missing-value count again.
- **Cells 16–19:** one-hot encoding (`get_dummies`, `drop_first=True`); target encoded `ckd` → 1, `notckd` → 0; `head()`; target value counts.
- **Cells 21–22:** X / y split; `MinMaxScaler` **fitted on the full X before the split**.
- **Cell 24:** train/test split (80/20, `random_state=42`, **not stratified**).
- **Cell 25:** 4-fold `cross_val_score` on the training set.
- **Cells 26–27:** fit Logistic Regression; predict and print `classification_report` on the test set.
**Verbatim run fails on the current environment.** Running the cells
exactly as written under pandas 3.1.1 raises
`ValueError: could not convert string to float: '\t?'` at the `MinMaxScaler`
step, because the chained `inplace=True` replacements never execute under
Copy-on-Write: `"ckd\t"` stays a third target class, `"\t?"` stays in `rc` /
`wc` / `pcv`, and the mode/mean fills never happen. The notebook therefore
applies the identical operations in assignment form. This is a fix to make
the author's own code run, not a change to the pipeline.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset used for this run | dataset `mansoordaku/ckdisease` (the same `ckdisease` input the notebook uses), downloaded with the the CLI |
| Local copy in this repo | `data/kidney_disease.csv` (400 rows, 48,551 bytes) |
| Rows | **400** |
| Columns | **26** — `id`, `age`, `bp`, `sg`, `al`, `su`, `rbc`, `pc`, `pcc`, `ba`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`, **`classification`** (target) |
| Target | `classification`: `ckd` = 1, `notckd` = 0 |
| Target distribution (raw) | `ckd`: **248 (62.0%)**; `notckd`: **150 (37.5%)**; `ckd\t` (tab artefact): **2 (0.5%)** — cleaned to 250 ckd (62.5%) vs 150 notckd (37.5%) |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **1,009 cells** in total, spread over 24 of 25 columns |
| Train / test split | 80/20, **not stratified**, seed 42 → train **320** (198 ckd, 122 notckd), test **80** (52 ckd, 28 notckd) |
### Missing values
| Column | Missing | Missing (%) |
|---|---|---|
| rbc | 152 | 38.0% |
| rc | 130 | 32.5% |
| wc | 105 | 26.25% |
| pot | 88 | 22.0% |
| sod | 87 | 21.75% |
| pcv | 70 | 17.5% |
| pc | 65 | 16.25% |
| hemo | 52 | 13.0% |
| su | 49 | 12.25% |
| sg | 47 | 11.75% |
| al | 46 | 11.5% |
| bgr | 44 | 11.0% |
| bp | 12 | 3.0% |
| age | 9 | 2.25% |
| sc | 17 | 4.25% |
| bu | 19 | 4.75% |
| pcc, ba, htn, dm, cad | 4, 4, 2, 2, 2 | ≤1.0% |
| appet, pe, ane | 1 each | 0.25% |
Handling, exactly : tab artefacts cleaned first
(`"ckd\t"` → `"ckd"`; `"\tno"` / `"\tyes"` / `" yes"` in `dm`/`cad`;
`"\t?"` → NaN in `rc`/`wc`; `"\t?"` and `"\t43"` → NaN in `pcv`),
then categorical columns filled with the **mode** and numeric columns with
the **mean** — both computed on the **full dataset before the split**
(see the leakage audit in Section 6.1: this is methodologically leaky but
empirically changes nothing here).
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| age | 51.48 | 17.17 | 2 | 55 | 90 |
| bp | 76.47 | 13.68 | 50 | 80 | 180 |
| sg | 1.017 | 0.006 | 1.005 | 1.02 | 1.025 |
| al | 1.02 | 1.35 | 0 | 0 | 5 |
| su | 0.45 | 1.10 | 0 | 0 | 5 |
| bgr | 148.04 | 79.28 | 22 | 121 | 490 |
| bu | 57.43 | 50.50 | 1.5 | 42 | 391 |
| sc | 3.07 | 5.74 | 0.4 | 1.3 | 76 |
| sod | 137.53 | 10.41 | 4.5 | 138 | 163 |
| pot | 4.63 | 3.19 | 2.5 | 4.4 | 47 |
| hemo | 12.53 | 2.91 | 3.1 | 12.65 | 17.8 |
| pcv | 38.88 | 8.99 | 9 | 40 | 54 |
| wc | 8406.12 | 2944.47 | 2200 | 8000 | 26400 |
| rc | 4.71 | 1.03 | 2.1 | 4.8 | 8.0 |
### Notes on the dataset
The rows are **not shuffled**: rows 0–249 are all `ckd` and rows 250–399
are all `notckd` (2 class changes in the whole file). The `id` column is
therefore a near-perfect proxy for the target
(corr(`id`, target) = **−0.8385**), and the pipeline keeps `id` as a
model feature. The fitted model gives `id` the **largest coefficient of
any feature (−3.7097)**. This is real leakage in the pipeline and
is quantified in Section 6. Dropping `id` leaves the headline test
accuracy unchanged (0.9875) but lowers 5-fold CV accuracy from 0.9975 to
0.9825 — so `id` inflates the cross-validation score, not the test score.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the data (`eda_df`), so they cannot change the training
data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 400 rows × 26 columns; `pcv`/`wc`/`rc` read as strings because of `"\t?"` values |
| 2 | First 10 rows | `head(10)` | Real patient records; first rows are all `ckd` |
| 3 | Last 10 rows | `tail(10)` | Last rows are all `notckd` — first hint the file is class-ordered |
| 4 | Descriptive statistics | `describe()` | Mean age ≈ 51, mean haemoglobin ≈ 12.5, serum creatinine max 76 |
| 5 | Target balance | Counts, % and bar chart | ckd 248 (62.0%), notckd 150 (37.5%), `ckd\t` 2 (0.5%) |
| 6 | Missing values | Literal NaN counts and % | 1,009 missing cells; worst: rbc 152 (38.0%), rc 130 (32.5%), wc 105 (26.25%) |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; `id` 0–399, all unique |
| 8 | Histograms of all numeric features | 14 histograms | `sc`, `bu`, `bgr` strongly right-skewed; `sg` takes only 5 values |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 14 boxplots | Most outliers in `su` (61, 17.4%) and `sc` (51, 13.3%); outliers kept — they are real values |
| 10 | Correlation matrix (numbers) | Full correlation table | `hemo`–target −0.77, `pcv`–target −0.74, `sg`–target −0.73 |
| 11 | Correlation heatmap | Heatmap of the same matrix | `hemo`/`pcv`/`sg` are the darkest cells in the target column |
| 12 | Haemoglobin by target | Histograms + KDE by target | ckd mean hemo 10.65 vs notckd 15.19 — almost no overlap |
| 13 | Serum creatinine by target | Histograms + KDE by target | ckd mean sc 4.42 vs notckd 0.87 |
| 14 | Specific gravity by target | Histograms + KDE by target | ckd mean sg 1.014 vs notckd 1.022; only 5 distinct values |
| 15 | Age by target | Histograms + KDE by target | ckd mean age 54.5 vs notckd 46.5; large overlap |
| 16 | Haemoglobin vs serum creatinine by target | Scatter plot, coloured by target | The two groups separate almost cleanly in this plane |
| 17 | Packed cell volume by target | Boxplot | ckd median pcv ≈ 33 vs notckd ≈ 46 |
| 18 | Albumin level by target | Counts + stacked histogram | **No notckd patient has albumin > 0** (mean 0.0) |
| 19 | Group means by target | Mean per feature, both groups | Biggest gaps: pcv −13.4, bgr +67.7, bu +39.6, hemo −4.5, sc +3.5 |
| 20 | Pair relationships | Pair plot (hemo, sc, pcv, age) | The groups separate in almost every pair of these four features |
| 21 | Categorical counts (rbc, pc, pcc, ba) | Crosstabs + stacked bars | `pc = abnormal`, `pcc = present`, `ba = present` occur almost only in ckd |
| 22 | Categorical counts (htn, dm, cad, appet, pe, ane) | Crosstabs + stacked bars | `htn = yes`, `dm = yes`, `cad = yes` occur almost only in ckd |
| 23 | CKD rate by comorbidity | Rate table + chart | **htn=yes: 1.000 (n=147); dm=yes: 1.000 (n=137); cad=yes: 1.000 (n=34)** — every hypertensive, diabetic or CAD patient in this file has CKD |
| 24 | CKD rate by albumin level | Rate table + chart | al=0: 0.271 (n=199); **al≥1: 1.000 (n=155)** |
| 25 | CKD rate by specific gravity | Rate table + chart | sg ≤1.015: 1.000 (n=166); sg=1.020: 0.293 (n=106); sg=1.025: 0.136 (n=81) |
| 26 | Correlation of every feature with target, ranked | Ranked table + bar chart | hemo −0.769, pcv −0.741, sg −0.732, rc −0.699, al +0.627, bgr +0.420 |
| 27 | Missingness chart | Bar chart of missing % | Same numbers as EDA 6, visualised: rbc/rc/wc dominate |
| 28 | Class-ordering check (the leakage EDA) | CKD rate by `id` decile + corr | Deciles 0–5: 1.000; decile 6: 0.250; deciles 7–9: 0.000; corr(`id`, target) = −0.8385 |
| 29 | Single-feature AUCs (leakage screen) | AUC per feature + chart | hemo 0.966, pcv 0.958, sg 0.928, sc 0.908, al 0.880 — single lab values nearly decide the target alone |
| 30 | CKD rate by age band | Rate table + chart | ≤30: 0.451 (n=51); 31–45: 0.384 (n=73); 46–60: 0.652 (n=135); 60+: 0.780 (n=132) |
**Main EDA conclusions:** the classes are separated almost deterministically
by ordinary lab values. Haemoglobin alone separates the target at AUC 0.966
(low hemo = ckd), packed cell volume at 0.958, specific gravity at 0.928.
Several features are perfect rules in this file: every patient with
hypertension, diabetes, coronary artery disease, albumin ≥ 1 or specific
gravity ≤ 1.015 has CKD, and no notckd patient has albumin or sugar above 0.
That is a property of this small, selected dataset — not of the model — and
it is the main reason a plain Logistic Regression reaches ~99%. The file is
also sorted by class, which makes the `id` column a leaking feature
(EDA 28).
---
## 4. Models
One model only, exactly .
(mode/mean imputation on the full data, one-hot encoding with
`drop_first=True`, `MinMaxScaler` fitted on the full X, 80/20 split with
seed 42 and no stratification).
| Model | Settings (base) | Features |
|---|---|---|
| Logistic Regression | `LogisticRegression()` defaults (`C=1.0`, `max_iter=100`, lbfgs), seed 42 | 25 scaled features, **including `id`** |
Feature list (25): `id`, `age`, `bp`, `sg`, `al`, `su`, `bgr`, `bu`, `sc`,
`sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`, `rbc_normal`, `pc_normal`,
`pcc_present`, `ba_present`, `htn_yes`, `dm_yes`, `cad_yes`, `appet_poor`,
`pe_yes`, `ane_yes`.
No tuning was done — the does none, and none was added.
---
## 5. Results accuracy
The "99%"
is the notebook's title claim. The "Verified" column is what this project
actually measured by running the code (test set n=80, seed 42).
| Model | Verified accuracy (this run) | Verified precision | Verified recall | Verified F1 | Verified ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.9875** (79/80, 1 error) | 1.0000 | 0.9808 | 0.9903 | 1.0000 |
| Logistic Regression (leak-free audit) | **0.9875** (79/80, 1 error) | 1.0000 | 0.9800 | 0.9899 | 1.0000 |
| Logistic Regression (leak-free, no `id`) | **0.9875** (79/80, 1 error) | 1.0000 | 0.9800 | 0.9899 | 1.0000 |
Full table: `outputs/tables/model_comparison.csv`.
**What this means:** the verified test accuracy is 0.9875, i.e. one error
short of the titled 99% — and on a test set of 80, a single error moves
accuracy by 1.25 points, so "99%" and "98.75%" are the same result within
one patient. The 4-fold CV mean on the training set is **0.9938**
(scores 1.0000, 0.9750, 1.0000, 1.0000; std 0.0108), which rounds to 99%
and is the most likely origin of the title claim. The claim is therefore
**verified in substance, but it is a one-error-away-from-perfect score on
80 patients of a near-deterministic dataset** — see Sections 6 and 8 before
quoting it.
**Best test accuracy: 0.9875** (all three pipelines tie — the single test
error is the same kind of miss in each).
**Best F1 (0.9903):** the pipeline.
**Best ROC-AUC: 1.0000** (all three).
---
## 6. Model validation
### 6.1 Leakage audit — what was checked and what it showed
Four possible leakage routes were checked. Two are real, two are not:
| # | Suspected leak | Verdict | Evidence |
|---|---|---|---|
| 1 | `id` kept as a feature, file sorted by class | **REAL LEAK** | Rows 0–249 all ckd, 250–399 all notckd; corr(`id`, target) = −0.8385; `id` has the largest model coefficient (−3.7097). Dropping `id` lowers 5-fold CV accuracy 0.9975 → 0.9825, but test accuracy stays 0.9875 |
| 2 | Imputation (mode/mean) + `MinMaxScaler` fitted on the full data before the split | **REAL but negligible** | Methodologically wrong (test rows contribute to the fill/scale statistics), but the leak-free run (train-only fit, stratified split, same seed) gives the identical test accuracy 0.9875 and the identical single error |
| 3 | A target-derived / computed feature (e.g. eGFR from creatinine) | **NOT FOUND** | No computed column exists. `sc`, `hemo`, `pcv`, `sg` are raw lab measurements — but they are near-deterministic predictors in this file (EDA 23–25, 29), which is a dataset property, not leakage |
| 4 | Non-stratified split | **Minor** | Test set is 52/80 ckd (65.0%) vs 62.5% overall; the leak-free stratified run gives the same result |
**Bottom line of the audit:** the 99% is **not** an artefact of leakage.
Removing the leaking `id` column and fixing the pre-split fitting leaves
the test accuracy at 0.9875 and the CV accuracy at 0.9825–0.9975. What the
99% really reflects is that this 400-row dataset is almost perfectly
separable on routine lab values (single-feature AUCs up to 0.966, several
perfect rules). That is the caveat, not a hidden leak.
### 6.2 4-fold cross-validation (source setting, training set, n=320)
| Fold | Accuracy |
|---|---|
| 1 | 1.0000 |
| 2 | 0.9750 |
| 3 | 1.0000 |
| 4 | 1.0000 |
| **Mean ± std** | **0.9938 ± 0.0108** |
### 6.3 5-fold cross-validation (leak-free pipeline, full data, n=400)
StratifiedKFold, 5 splits, shuffle, seed 42. Full table: `outputs/tables/cv_table.csv`.
| Pipeline | CV accuracy mean | CV accuracy scores | CV F1 mean | CV ROC-AUC mean |
|---|---|---|---|---|
| Leak-free (with `id`) | 0.9975 | 1.0000, 1.0000, 1.0000, 1.0000, 0.9875 | 0.9980 | 1.0000 |
| Leak-free (without `id`) | 0.9825 | 0.9750, 0.9750, 0.9875, 0.9875, 0.9875 | 0.9858 | — |
### 6.4 Confusion matrices (test set, n=80; rows = true, columns = predicted)
| Model | [[TN, FP], [FN, TP]] |
|---|---|
| Logistic Regression | [[28, 0], [1, 51]] |
| Logistic Regression (leak-free audit) | [[30, 0], [1, 49]] |
| Logistic Regression (leak-free, no `id`) | [[30, 0], [1, 49]] |
Chart: `outputs/figures/confusion_matrices.png`.
Every pipeline makes exactly one error: a single ckd patient predicted
notckd. No notckd patient is ever predicted ckd.
### 6.5 ROC-AUC
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 1.0000 |
| Logistic Regression (leak-free audit) | 1.0000 |
| Logistic Regression (leak-free, no `id`) | 1.0000 |
Chart: `outputs/figures/roc_curves.png`. All three curves are perfect on
this test set — which, again, says more about the dataset than the model.
### 6.6 Classification report (test set, source pipeline)
Full table: `outputs/tables/classification_report.csv`.
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| notckd (0) | 0.9655 | 1.0000 | 0.9825 | 28 |
| ckd (1) | 1.0000 | 0.9808 | 0.9903 | 52 |
| macro avg | 0.9828 | 0.9904 | 0.9864 | 80 |
| weighted avg | 0.9879 | 0.9875 | 0.9875 | 80 |
### 6.7 Repeated-seed stability (seeds 0–9, test n=80 each)
Full table: `outputs/tables/seed_stability.csv`.
| Seed | Source pipeline | Leak-free pipeline |
|---|---|---|
| 0 | 1.0000 | 1.0000 |
| 1 | 0.9875 | 1.0000 |
| 2 | 0.9875 | 1.0000 |
| 3 | 1.0000 | 1.0000 |
| 4 | 1.0000 | 0.9875 |
| 5 | 1.0000 | 0.9875 |
| 6 | 0.9750 | 1.0000 |
| 7 | 1.0000 | 1.0000 |
| 8 | 1.0000 | 0.9875 |
| 9 | 1.0000 | 1.0000 |
| **Mean** | **0.9950** | **0.9963** |
| **Min – max** | 0.9750 – 1.0000 | 0.9875 – 1.0000 |
The 99% is stable across splits: the worst seed still gives 0.9750.
For scale, always predicting the majority class (ckd) would give 0.625.
### 6.8 Logistic Regression coefficients (scaled features)
Full table: `outputs/tables/lr_coefficients.csv`. Chart: `outputs/figures/lr_coefficients.png`.
| Feature | Coefficient |
|---|---|
| `id` | **−3.7097** (largest — the leaking row identifier) |
| `sg` | −2.7911 |
| `hemo` | −1.8598 |
| `al` | +1.5652 |
| `dm_yes` | +1.5117 |
| `pcv` | −1.4915 |
| `htn_yes` | +1.4688 |
| `appet_poor` | +1.1669 |
| `pe_yes` | +1.0190 |
| `pc_normal` | −0.7727 |
| `rbc_normal` | −0.6203 |
| `bp` | +0.5751 |
| `ane_yes` | +0.5417 |
| `su` | +0.4712 |
| `bgr` | +0.4587 |
| `wc` | +0.4457 |
| `rc` | −0.4088 |
| `ba_present` | +0.3081 |
| `bu` | +0.3005 |
| `pcc_present` | +0.2937 |
| `sod` | −0.2398 |
| `sc` | +0.2253 |
| `cad_yes` | +0.1748 |
| `age` | +0.0272 |
| `pot` | −0.0064 |
The clinically sensible signs are there (low haemoglobin / low pcv / low
specific gravity → ckd; albumin, diabetes, hypertension → ckd), but the
single biggest driver is the row number — the model is partly classifying
by where the patient sits in the file.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.
### Figures — `outputs/figures/` (25 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Target bar chart (248 ckd / 150 notckd / 2 `ckd\t`) |
| `eda08_histograms.png` | Histograms of all 14 numeric features |
| `eda09_boxplots.png` | Boxplots of all 14 numeric features |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_hemo_by_target.png` | Haemoglobin distribution by target |
| `eda13_sc_by_target.png` | Serum creatinine distribution by target |
| `eda14_sg_by_target.png` | Specific gravity distribution by target |
| `eda15_age_by_target.png` | Age distribution by target |
| `eda16_hemo_vs_sc.png` | Haemoglobin vs serum creatinine, coloured by target |
| `eda17_pcv_by_target.png` | Boxplot, packed cell volume by target |
| `eda18_albumin_by_target.png` | Albumin level by target |
| `eda20_pairplot.png` | Pair plot (hemo, sc, pcv, age) |
| `eda21_cat_rbc_pc.png` | Stacked bars: rbc / pc / pcc / ba by target |
| `eda22_cat_comorbidity.png` | Stacked bars: htn / dm / cad / appet / pe / ane by target |
| `eda23_comorbidity_rates.png` | CKD rate by hypertension / diabetes / CAD |
| `eda24_albumin_rates.png` | CKD rate by albumin level |
| `eda25_sg_rates.png` | CKD rate by specific gravity |
| `eda26_feature_target_corr.png` | Ranked correlation of each feature with target |
| `eda27_missingness.png` | Missing values by column (%) |
| `eda28_id_order_check.png` | CKD rate by `id` decile — the file is sorted by class |
| `eda29_single_feature_auc.png` | Single-feature separability (max AUC, 1−AUC) |
| `eda30_age_bands.png` | CKD rate by age band |
| `confusion_matrices.png` | Confusion matrix, source pipeline (test n=80) |
| `roc_curves.png` | ROC curves: source vs leak-free vs no-`id` |
| `lr_coefficients.png` | Logistic Regression coefficients |
### Tables — `outputs/tables/` (22 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Target counts and percentages (raw values) |
| `missing_counts.csv` | Literal NaN counts and % per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_outcome.csv` | Mean per feature, by target, with difference |
| `eda21_categorical_counts.csv` | Crosstab counts: rbc / pc / pcc / ba by target |
| `eda22_categorical_counts.csv` | Crosstab counts: htn / dm / cad / appet / pe / ane by target |
| `eda23_comorbidity_rates.csv` | Patient counts and CKD rate by htn / dm / cad |
| `eda24_albumin_rates.csv` | Patient counts and CKD rate by albumin level |
| `eda25_sg_rates.csv` | Patient counts and CKD rate by specific gravity |
| `eda26_feature_target_corr.csv` | Ranked correlation of each feature with target |
| `eda27_missingness.csv` | Missing values by column (%) |
| `eda28_id_order_check.csv` | Patient counts and CKD rate by `id` decile |
| `eda29_single_feature_auc.csv` | Single-feature AUC and separability per feature |
| `eda30_age_bands.csv` | Patient counts and CKD rate by age band |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — 3 pipelines |
| `classification_report.csv` | Precision, recall, F1 per class, source pipeline |
| `cv_table.csv` | 5-fold CV accuracy, F1, ROC-AUC (leak-free pipeline) |
| `lr_coefficients.csv` | Logistic Regression coefficients, ranked by |coef| |
| `seed_stability.csv` | Test accuracy per seed 0–9, source vs leak-free |
| `validation_summary.csv` | All leakage-audit numbers in one table |
### Other files in this folder
| File | Content |
|---|---|
| `kidney-disease-99.ipynb` | **The new notebook** — 46 code cells, 0 markdown cells, executed, no errors |
| `data/kidney_disease.csv` | The dataset (400 rows, `mansoordaku/ckdisease`) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
the file. The verified numbers stand on their own; the title claim is
consistent with them (CV mean 0.9938, test 0.9875) but is not a
file-recorded result.
2. **Tiny test set.** The test set has only 80 patients. One error moves
verified 98.75% is a single patient. Use the cross-validation
(Section 6.2–6.3) and the seed table (Section 6.7) as the honest estimate.
3. **The dataset is near-deterministic.** Single lab values separate the
classes at AUC 0.93–0.97, and several features are perfect rules in this
file (hypertension, diabetes, CAD, albumin ≥ 1, specific gravity ≤ 1.015
all imply CKD here). A model that scores 99% on this file has not shown
it can do anything useful on real, unselected patients, where none of
those rules hold.
4. **Real leakage in the pipeline: `id`.** The file is sorted by
class, `id` is kept as a feature, and it carries the largest coefficient.
Dropping it does not change the test score here, but any reuse of this
pipeline on a differently ordered file would behave differently, and the
CV score is inflated by it (0.9975 → 0.9825 without `id`).
5. **Pre-split imputation and scaling.** Mode/mean fills and the MinMax
scaler were fitted on the full data before the split, so test rows
influenced the training statistics. The audit shows the effect is
negligible on this dataset, but the procedure is still wrong and was
corrected in the audit pipelines.
6. **Heavy missingness, simply filled.** 1,009 missing cells (rbc missing
for 38% of patients). Mode/mean filling is a crude fix, not a real
measurement, and 38% missing on a predictor is a lot to paper over.
7. **Single old dataset, single population, no external test set.** 400
patients from one source, collected years ago. No separate hospital or
population was used to check the model, the 0.5 decision threshold was
not tuned, and there is no calibration check.
8. **Not a medical device.** This is a learning / portfolio notebook. It
must not be used to diagnose kidney disease or to make treatment
decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 20-kidney-disease-99
# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
kidney-disease-99.ipynb \
--output kidney-disease-99.ipynb \
--ExecutePreprocessor.timeout=600
```
The notebook reads `data/kidney_disease.csv` if present; if the file is
missing it downloads it with the the CLI
Running it
regenerates all files under `outputs/figures/` and `outputs/tables/`.
Runtime is about 4 minutes (mostly the pair plot and the repeated-seed
validation loop).
Environment used for the verified run: Python 3.12.3, pandas 3.1.1,
scikit-learn 1.9.1, numpy 2.5.5, matplotlib 3.11.2, seaborn 0.13.2.
---
