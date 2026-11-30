# Kidney Disease — Accuracy (Chronic Kidney Disease)
An ML notebook, with a full 30-cell EDA,
model training and a leakage audit.
Training and results are identical to the checked baseline (same split, seed 42,
same preprocessing values, same single model: Logistic Regression). Only the
variable names were renamed consistently throughout the notebook, 30 EDA cells
(EDA 1–EDA 30) were added, and a validation audit was added (leak-free pipeline,
drop-`id` comparison, repeated-seed stability). No new models were added and
nothing in the training pipeline was changed.
- **Dataset:** Chronic Kidney Disease — 400 rows, 25 features, target `classification` (ckd / notckd)
- **Notebook:** `kidney-disease-99.ipynb` (46 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=80, seed 42)
These numbers
were produced by running the code. The verified test accuracy is 0.9875
(79/80, one error); the 4-fold CV mean is 0.9938, which rounds to 99%.
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.9875** | 1.0000 | 0.9808 | 0.9903 | 1.0000 |
| Logistic Regression (leak-free audit) | 0.9875 | 1.0000 | 0.9800 | 0.9899 | 1.0000 |
| Logistic Regression (leak-free, no `id`) | 0.9875 | 1.0000 | 0.9800 | 0.9899 | 1.0000 |
5-fold CV (leak-free pipeline, n=400): accuracy 0.9975 with `id`, 0.9825 without
`id`. Repeated seeds 0–9: source pipeline mean 0.9950 (min 0.9750), leak-free
mean 0.9963. Majority-class baseline is 0.625.
## What's inside
- `kidney-disease-99.ipynb` — clean notebook: 46 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
source-faithful preprocessing, Logistic Regression + 4-fold CV, validation (leak-free pipeline, drop-`id`, repeated seeds)
- `data/kidney_disease.csv` — dataset (400 rows)
- `outputs/figures/` — 25 PNG charts
- `outputs/tables/` — 22 CSV tables (model comparison, CV, classification report, leakage audit, …)
## Key charts
![CKD rate by id decile — the file is sorted by class](outputs/figures/eda28_id_order_check.png)
![Single-feature separability](outputs/figures/eda29_single_feature_auc.png)
![Confusion matrix, source pipeline](outputs/figures/confusion_matrices.png)
![ROC curves — source vs leak-free vs no-id](outputs/figures/roc_curves.png)
![Logistic Regression coefficients](outputs/figures/lr_coefficients.png)
![Correlation heatmap](outputs/figures/eda11_correlation_heatmap.png)
## How to run
```bash
cd 20-kidney-disease-99
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
kidney-disease-99.ipynb \
--output kidney-disease-99.ipynb \
--ExecutePreprocessor.timeout=600
```
Runs in about 4 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
The notebook reads `data/kidney_disease.csv` if present, otherwise downloads it
with the the CLI (`mansoordaku/ckdisease`).
