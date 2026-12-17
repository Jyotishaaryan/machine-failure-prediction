# Machine Failure Prediction

> Predicts whether an industrial milling machine is about to fail from its operating and sensor readings, so maintenance happens before the breakdown instead of after it.

![Predicting machine failure from sensor readings](docs/demo.gif)

![Precision-recall and ROC curves for the four models on the held-out test set](reports/figures/model_comparison_curves.png)

**Live demo:** none. This is an offline pipeline; see Usage to run it on your own CSV.

## Features

- Two physically motivated features on top of the raw sensors: `temp_diff` (process minus air temperature) and `power_w` (torque x angular velocity).
- Leakage control: the five failure-mode flags (TWF, HDF, PWF, OSF, RNF) are only recorded once a failure has happened, so they are kept out of the features and used for error analysis only.
- Four models compared on the same split: Logistic Regression, Random Forest, XGBoost and LightGBM, each with class-imbalance handling.
- Tuning by 3-fold stratified cross-validation on PR-AUC, because accuracy is meaningless at a 3.4% positive rate.
- Operating threshold picked on out-of-fold predictions by F2, which weights recall twice, because a missed failure costs far more than an extra inspection.
- Prediction CLI for new machine readings.
- Error analysis by failure mode, plus SHAP, feature-importance and PR/ROC figures.

## Tech Stack

- Python 3 with pandas and scikit-learn
- XGBoost and LightGBM for the tree models
- SHAP and matplotlib for the figures
- joblib for the saved pipelines
- Jupyter for the executed EDA notebook

## Getting Started

### Prerequisites

- Python 3.10 or newer
- pip

### Installation

```bash
git clone https://github.com/Jyotishaaryan/machine-failure-prediction.git
cd machine-failure-prediction
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Environment Variables

None. The dataset is committed in `data/ai4i2020.csv`, so there is nothing to download or configure.

### Usage

```bash
# 1. EDA and experimentation (executed notebook with all outputs)
jupyter notebook notebooks/01_eda.ipynb

# 2. Train and tune the four models
python -m src.train              # all models
python -m src.train --model lightgbm

# 3. Pick the final model and threshold, write models/final_model.joblib
python -m src.finalize

# 4. Regenerate the evaluation figures and error analysis
python -m src.evaluate

# 5. Predict on new data
python -m src.predict --input new_machines.csv --output predictions.csv
```

A prediction CSV needs the raw columns `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]` and `Tool wear [min]`.

## Results

Held-out test set, final LightGBM at threshold 0.22:

| Precision | Recall | F1 | F2 | Confusion matrix |
|---|---|---|---|---|
| 0.731 | 0.838 | 0.781 | 0.814 | TN 1911, FP 21, FN 11, TP 57 |

57 of 68 test failures are caught, at the cost of 21 false alarms, about 1% of healthy runs. All 11 misses are tool-wear failures, which carry a random component in the data-generating process; every heat-dissipation, power and overstrain failure is caught.

Model comparison, from `reports/evaluation_report.md`:

| Model | CV PR-AUC (train) | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| logistic_regression | 0.495 | 0.450 | 0.929 |
| random_forest | 0.867 | 0.858 | 0.970 |
| xgboost | 0.844 | 0.866 | 0.978 |
| lightgbm | 0.872 | 0.897 | 0.973 |

**Read the numbers honestly.** During development the test set was scored once while the comparison table was being built, so the held-out figures are exploratory estimates, not a pristine untouched holdout. The selection was then redone using training data only (model choice by cross-validation PR-AUC, threshold by out-of-fold predictions), and it independently picks the same winner. The CV column is the clean comparison.

**Limitations.** The dataset is synthetic with rule-based failure generation, so scores are optimistic against real sensor data; the test split holds only 68 failures, so the metrics carry wide confidence intervals; and there is no timestamp column, so no temporal validation was possible.

## Screenshots

| Confusion matrix (final model) | Feature importance |
|---|---|
| ![Confusion matrix](reports/figures/confusion_matrix_final.png) | ![Feature importance](reports/figures/feature_importance.png) |

| Precision-recall and ROC curves | SHAP summary |
|---|---|
| ![Model comparison curves](reports/figures/model_comparison_curves.png) | ![SHAP summary](reports/figures/shap_summary.png) |

## Folder Structure

```
machine-failure-prediction/
├── data/ai4i2020.csv          # dataset (UCI AI4I 2020)
├── notebooks/01_eda.ipynb     # EDA and experimentation, executed
├── src/
│   ├── data.py                # loading and data-quality checks
│   ├── features.py            # temp_diff, power_w
│   ├── train.py               # per-model training and tuning
│   ├── finalize.py            # model selection, threshold, final artifact
│   ├── evaluate.py            # figures and error analysis
│   └── predict.py             # prediction CLI
├── models/                    # saved pipelines (joblib)
├── reports/
│   ├── evaluation_report.md   # full evaluation report
│   ├── metrics.json           # all metrics
│   └── figures/               # PR/ROC, confusion matrix, importances, SHAP
├── WALKTHROUGH.md             # pipeline, decisions and likely interview questions
└── requirements.txt
```

## Contributing

Pull requests are welcome. For bigger changes, open an issue first.

## Author

**Jyotish Aaryan**

- GitHub: [github.com/Jyotishaaryan](https://github.com/Jyotishaaryan)

Dataset: [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).
