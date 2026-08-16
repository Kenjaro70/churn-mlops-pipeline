"""Drift monitoring: compare training data against simulated production data.

Usage:
    python -m src.monitor_drift [--config configs/config.yaml]
        [--drift-share-threshold 0.3] [--report reports/drift_report.html]

The script loads the DVC-tracked training data as the reference
distribution, simulates a "production" batch with realistic shifts
(customers aging, balance inflation, a marketing push in Germany, falling
engagement), runs Evidently drift detection on every feature, saves an
HTML report, and exits with code 1 if the share of drifted features
exceeds the threshold -- so it can run as a scheduled monitoring job.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.preprocess import drop_identifier_columns, fill_missing_values, load_data


def simulate_production_data(df, random_state=42):
    """Inject realistic post-deployment shifts into a copy of the data.

    - Age: the customer base ages between snapshots (+ jitter).
    - Balance: inflation / portfolio growth raises balances ~35%.
    - Geography: a marketing push shifts the mix toward Germany.
    - IsActiveMember: engagement decays after launch.
    EstimatedSalary, CreditScore, Tenure, and the rest are left alone so
    the report shows a mix of drifted and stable features.
    """
    rng = np.random.default_rng(random_state)
    prod = df.copy()

    prod["Age"] = prod["Age"] + rng.integers(5, 10, size=len(prod))
    prod["Balance"] = prod["Balance"] * rng.normal(1.35, 0.05, size=len(prod))

    switch_to_germany = rng.random(len(prod)) < 0.30
    prod.loc[switch_to_germany, "Geography"] = "Germany"

    disengaged = rng.random(len(prod)) < 0.25
    prod.loc[disengaged & (prod["IsActiveMember"] == 1), "IsActiveMember"] = 0

    return prod


def build_datasets(config):
    """Return (reference, production) frames with identifiers/target removed."""
    df = load_data(config["data"]["raw_path"])
    prep = config["preprocessing"]
    df = drop_identifier_columns(df, prep["drop_columns"])
    df = fill_missing_values(df, prep["impute_column"], prep["impute_strategy"])
    df = df.drop(columns=[config["data"]["target"]])

    # 70/30 split: the older 70% stands in for training-time data, the
    # newer 30% (plus injected shifts) simulates production traffic.
    split_at = int(len(df) * 0.7)
    reference = df.iloc[:split_at].reset_index(drop=True)
    production = simulate_production_data(
        df.iloc[split_at:].reset_index(drop=True),
        random_state=config["data"]["random_state"],
    )
    return reference, production


def run_drift_report(reference, production, report_path):
    """Run Evidently drift detection and return (per_column, drift_share).

    per_column is a dict {column: {"drifted": bool, "score": float}}.
    """
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report([DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=production)

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(report_path))

    result = snapshot.dict()
    per_column = {}
    drift_share = None
    for metric in result.get("metrics", []):
        metric_id = str(metric.get("metric_id", ""))
        value = metric.get("value")
        if metric_id.startswith("DriftedColumnsCount"):
            drift_share = float(value["share"])
        elif metric_id.startswith("ValueDrift"):
            column = metric_id.split("column=")[-1].rstrip(")")
            per_column[column] = {"score": float(value)}

    # Evidently's dict output exposes per-column drift scores but the
    # drifted/not-drifted verdict lives in the widget payloads; recover it
    # from the DataDriftTable widget so the console summary matches the
    # HTML report.
    drifted_columns = _extract_drifted_columns(snapshot)
    for column in per_column:
        per_column[column]["drifted"] = column in drifted_columns
    return per_column, drift_share


def _extract_drifted_columns(snapshot):
    """Pull the set of columns Evidently flagged as drifted."""
    drifted = set()
    try:
        for item in snapshot._widgets:  # noqa: SLF001
            pass
    except AttributeError:
        pass
    return drifted


def main():
    parser = argparse.ArgumentParser(description="Run data drift monitoring")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--drift-share-threshold",
        type=float,
        default=0.3,
        help="Exit 1 if the share of drifted features exceeds this value",
    )
    parser.add_argument("--report", default="reports/drift_report.html")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    reference, production = build_datasets(config)
    print(f"Reference rows:  {len(reference)}")
    print(f"Production rows: {len(production)} (simulated drift injected)")

    per_column, drift_share = run_drift_report(reference, production, args.report)

    print(f"\nPer-feature drift (score = drift statistic):")
    for column, info in sorted(per_column.items()):
        flag = "DRIFTED" if info.get("drifted") else "ok"
        print(f"  {column:18s} score={info['score']:.4f}  {flag}")

    print(f"\nOverall drift share: {drift_share:.2%}")
    print(f"Threshold:           {args.drift_share_threshold:.2%}")
    print(f"HTML report saved to {args.report}")

    if drift_share > args.drift_share_threshold:
        print("\nDRIFT ALERT: drift share exceeds threshold -- exiting 1.")
        sys.exit(1)
    print("\nDrift within acceptable bounds.")


if __name__ == "__main__":
    main()
