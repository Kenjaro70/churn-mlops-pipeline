"""Query MLflow experiments programmatically and report the best run.

Usage:
    python -m src.compare_experiments [--experiment bank-churn] [--metric f1]
"""

import argparse

import mlflow
import pandas as pd


def compare(experiment_name, primary_metric, tracking_uri="sqlite:///mlflow.db"):
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=[experiment_name])
    if runs.empty:
        raise SystemExit(
            f"No runs found in experiment '{experiment_name}'. "
            "Run 'python -m src.train' first."
        )

    metric_col = f"metrics.{primary_metric}"
    if metric_col not in runs.columns:
        raise SystemExit(
            f"Metric '{primary_metric}' was never logged in '{experiment_name}'."
        )

    display_cols = [
        c
        for c in [
            "tags.mlflow.runName",
            "params.model_type",
            "params.n_estimators",
            "params.max_depth",
            "params.class_weight",
            metric_col,
            "metrics.roc_auc",
            "metrics.accuracy",
            "metrics.precision",
            "metrics.recall",
        ]
        if c in runs.columns
    ]

    ranked = runs.sort_values(metric_col, ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print(f"\nAll runs in '{experiment_name}', ranked by {primary_metric}:\n")
    print(ranked[display_cols].to_string(index=False))

    best = ranked.iloc[0]
    print("\n" + "=" * 60)
    print(f"BEST RUN by {primary_metric}")
    print("=" * 60)
    print(f"  run_id:     {best['run_id']}")
    print(f"  run_name:   {best.get('tags.mlflow.runName', 'n/a')}")
    print(f"  model_type: {best.get('params.model_type', 'n/a')}")
    print(f"  {primary_metric}: {best[metric_col]:.4f}")
    for extra in ("roc_auc", "accuracy", "precision", "recall"):
        col = f"metrics.{extra}"
        if col in ranked.columns and extra != primary_metric:
            print(f"  {extra}: {best[col]:.4f}")
    return best


def main():
    parser = argparse.ArgumentParser(description="Compare MLflow runs")
    parser.add_argument("--experiment", default="bank-churn")
    parser.add_argument("--metric", default="f1", help="Primary metric to rank by")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()
    compare(args.experiment, args.metric, args.tracking_uri)


if __name__ == "__main__":
    main()
