# Drift Monitoring Analysis

`src/monitor_drift.py` compares the training data (reference: the older
70% of `data/churn.csv`, 7,000 rows) against a simulated production
batch (the newer 30%, 3,000 rows, with injected post-deployment shifts).
Evidently chose Wasserstein distance for numeric features and
Jensen-Shannon distance for categorical/binary ones (threshold 0.1 for
both). The full report is in `reports/drift_report.html`.

## Results

| Feature | Score | Verdict |
|---|---|---|
| Age | 0.678 (Wasserstein) | **DRIFTED** |
| Balance | 0.429 (Wasserstein) | **DRIFTED** |
| Geography | 0.175 (Jensen-Shannon) | **DRIFTED** |
| IsActiveMember | 0.088 (Jensen-Shannon) | ok (borderline) |
| CreditScore, EstimatedSalary, Tenure, Gender, HasCrCard, NumOfProducts | ≤ 0.036 | ok |

**Overall drift share: 30%** (3 of 10 features). With the default alert
threshold of 0.3 the script reports but does not alarm; at any stricter
threshold (e.g., `--drift-share-threshold 0.2`) it exits 1.

## 1. Which features showed drift and why?

- **Age** drifted because the simulated production customers are 5–9
  years older — modeling the real-world effect of a customer base aging
  between the training snapshot and deployment.
- **Balance** drifted due to a ~35% upward shift, simulating inflation
  and portfolio growth since training.
- **Geography** drifted because 30% of production customers were
  reassigned to Germany, simulating a successful marketing push in one
  market changing the country mix.
- **IsActiveMember** was also perturbed (25% of active members flipped
  to inactive), but its Jensen-Shannon score (0.088) landed just under
  the 0.1 threshold — a useful reminder that threshold-based detection
  can miss moderate real shifts, and that scores near the threshold
  deserve attention even without a formal flag.

The stable features (CreditScore, EstimatedSalary, Tenure, Gender,
HasCrCard, NumOfProducts) were left untouched by the simulation and
correctly show near-zero drift scores.

## 2. Would this drift likely affect model performance?

Yes, materially. Age, Geography (specifically `Geography_Germany`), and
Balance are among the strongest churn predictors in this dataset —
older customers and German customers churn at visibly higher rates in
the training data. The model was fit on a distribution where those
values were rarer:

- The scaler standardizes Age/Balance using training-time means, so
  shifted inputs land in regions of feature space the trees saw few
  examples of.
- The base churn rate itself likely changes when the population skews
  older and more German, so the model's calibration (and the F1 of the
  0.5 decision threshold) degrades even if ranking (ROC AUC) holds up
  longer.

This is classic covariate shift: inputs moved, and because the drifted
features are high-importance ones, prediction quality should be assumed
degraded until proven otherwise.

## 3. Recommended action

**Retrain, plus one investigation.** Concretely:

1. **Investigate first** (cheap, fast): confirm the shifts are genuine
   population changes rather than a data-pipeline bug (e.g., a unit
   change or a broken country field). Balance jumping ~35% across the
   board looks exactly like either inflation *or* a currency/unit bug —
   the HTML report's per-feature distributions make this quick to check.
2. **Retrain on a window that includes recent data** so the model learns
   the new Age/Balance/Geography distributions. The pipeline makes this
   cheap: update the DVC-tracked dataset, run `python -m src.train`, and
   the MLflow comparison plus CI performance gate will show whether the
   retrained model clears the thresholds.
3. **Keep monitoring**: schedule `src/monitor_drift.py` (it exits 1 on
   alert, so it slots into any scheduler/CI), and watch the borderline
   `IsActiveMember` score — if engagement keeps decaying it will cross
   the threshold next cycle.
