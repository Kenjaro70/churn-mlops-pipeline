# Bank Customer Churn — End-to-End MLOps Pipeline

A production-style MLOps pipeline around a simple churn classifier:
Git + DVC for data/code versioning, MLflow for experiment tracking,
pytest for automated testing, GitHub Actions for CI/CD, and Evidently
for drift monitoring. The model itself is deliberately simple — the
point of this project is the infrastructure around it.

## The dataset and task

**Bank Customer Churn** (the "Beta Bank" dataset used in the TripleTen
bootcamp, originally from [Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling)):
10,000 bank customers with demographics (`Geography`, `Gender`, `Age`),
account information (`CreditScore`, `Balance`, `Tenure`, `NumOfProducts`,
`HasCrCard`, `IsActiveMember`, `EstimatedSalary`), and a binary target
`Exited` — whether the customer left the bank.

- **Task:** binary classification (churn prediction)
- **Primary metric:** F1 (the target is ~80/20 imbalanced, so accuracy
  alone is misleading)
- **Feature mix:** numeric + categorical, with real missing values in
  `Tenure` (~9% of rows)

## Repository layout

```
├── .github/workflows/ci.yml   # CI pipeline: test job -> training job
├── configs/
│   ├── config.yaml            # default training config (all settings live here)
│   ├── ci.yaml                # config used by the CI training job
│   └── experiments/           # the 5 tracked experiment configs
├── data/
│   ├── churn.csv.dvc          # DVC pointer (actual CSV is DVC-tracked, not in Git)
│   └── sample/churn_sample.csv  # 1,500-row committed sample for CI and tests
├── notebooks/                 # earlier exploratory work (pre-pipeline)
├── reports/                   # Evidently drift reports (HTML)
├── src/
│   ├── preprocess.py          # pure preprocessing functions
│   ├── train.py               # config-driven training + MLflow logging + gate
│   ├── evaluate.py            # metrics + threshold checks
│   ├── compare_experiments.py # query MLflow runs, print the best one
│   └── monitor_drift.py       # Evidently drift detection, exits 1 on alert
├── tests/                     # unit, data validation, and model validation tests
├── mlflow.db                  # MLflow SQLite tracking store (committed so the
│                              #   experiment runs are inspectable in the UI;
│                              #   the logged model binaries in mlruns/ are not)
└── requirements.txt           # pinned dependencies
```

## Setup

```bash
git clone <this-repo>
cd <this-repo>
python -m venv .venv
.venv\Scripts\activate        # Windows (source .venv/bin/activate on Unix)
pip install -r requirements.txt
```

### Getting the data (DVC)

The training dataset is DVC-tracked. The default remote (`storage`) is a
**read-only HTTPS remote** backed by a public GitHub repo
([churn-mlops-dvc-storage](https://github.com/Kenjaro70/churn-mlops-dvc-storage))
served through `raw.githubusercontent.com`, so this works from any fresh
clone with no credentials:

```bash
dvc pull
```

`verify = true` is set on the remote, so DVC re-hashes downloads and
rejects corrupted content. There is also a second remote,
`localremote`, pointing at the development machine's push target
(`~/dvc-remotes/churn-mlops`, which is the working copy of the storage
repo). Publishing a new data version is:
`dvc push -r localremote`, then commit + push in the storage repo.

The committed 1,500-row sample (`data/sample/churn_sample.csv`) remains
as a belt-and-braces fallback: CI trains on it (`configs/ci.yaml`), and
the test suite falls back to it when `data/churn.csv` is absent.

## Running training

```bash
python -m src.train --config configs/config.yaml
```

The script reads *everything* (paths, hyperparameters, thresholds) from
the YAML config, logs params/metrics/model + the DVC data version to
MLflow, saves `models/churn_model.joblib`, and **exits non-zero** if the
model misses the minimum thresholds — that same behavior is the CI
quality gate.

### Experiments

Five tracked experiment configurations live in `configs/experiments/`:

| Run | Config | What changes |
|---|---|---|
| exp1-logreg-balanced | `exp1_logreg.yaml` | logistic regression baseline |
| exp2-dtree-depth7 | `exp2_decision_tree.yaml` | single decision tree |
| exp3-rf-shallow | `exp3_rf_shallow.yaml` | small/shallow random forest |
| exp4-rf-unweighted | `exp4_rf_unweighted.yaml` | RF without class weighting |
| exp5-rf-tuned | `exp5_rf_tuned.yaml` | larger tuned RF, balanced |

Run them all, then compare programmatically:

```bash
python -m src.compare_experiments --experiment bank-churn --metric f1
```

Or browse the UI (tracking lives in the committed SQLite store):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Running tests

```bash
pytest tests/ -v
```

Three levels: unit tests for the preprocessing functions (missing-value
handling, encoding, immutability, error cases), data validation tests
against the real dataset, and model validation tests that train a small
model and check output shape plus minimum performance.

## CI/CD

`.github/workflows/ci.yml` runs on every push / PR to `main`:

1. **test** — install pinned dependencies, `dvc pull` the dataset from
   the public HTTPS remote, run the full pytest suite.
2. **train** (needs `test`) — `dvc pull`, then run `src.train` with
   `configs/config.yaml` on the full dataset; the job fails if metrics
   fall below the thresholds. The trained model is uploaded as a build
   artifact. (`configs/ci.yaml` remains as a sample-data config for
   running without the remote.)

## Drift monitoring

```bash
python -m src.monitor_drift --config configs/config.yaml --drift-share-threshold 0.3
```

Uses the training data as the reference distribution and a simulated
production batch (aging customers, balance inflation, a German-market
push, decaying engagement) as current data. Prints per-feature drift, a
drift share, saves an HTML report to `reports/`, and exits 1 when the
drift share exceeds the threshold. See [MONITORING.md](MONITORING.md)
for the analysis of the drift found.
