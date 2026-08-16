"""Train a churn model from a YAML config, with MLflow tracking.

Usage:
    python -m src.train --config configs/config.yaml

Exits non-zero if the trained model misses any threshold in the config,
which lets CI use this script as a quality gate.
"""

import argparse
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import check_thresholds, compute_metrics
from src.preprocess import load_data, preprocess, split_features_target

MODEL_FACTORY = {
    "random_forest": RandomForestClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
}


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_data_version(raw_path):
    """Return the DVC md5 hash of the dataset, or a fallback label.

    The .dvc pointer file committed to Git records the hash of the exact
    data version used, so logging it makes every run reproducible.
    """
    dvc_file = Path(f"{raw_path}.dvc")
    if dvc_file.exists():
        pointer = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
        outs = pointer.get("outs", [])
        if outs and "md5" in outs[0]:
            return outs[0]["md5"]
    return "untracked"


def build_model(model_config):
    model_type = model_config["type"]
    if model_type not in MODEL_FACTORY:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Expected one of {sorted(MODEL_FACTORY)}"
        )
    params = {k: v for k, v in (model_config.get("params") or {}).items()}
    return MODEL_FACTORY[model_type](**params)


def log_model_artifact(model, features_train):
    """Log the fitted model to MLflow, tolerating both 2.x and 3.x APIs."""
    example = features_train.head(3)
    try:
        mlflow.sklearn.log_model(model, name="model", input_example=example)
    except TypeError:
        mlflow.sklearn.log_model(model, artifact_path="model", input_example=example)


def train(config):
    data_cfg = config["data"]

    df = load_data(data_cfg["raw_path"])
    processed = preprocess(df, config)
    features, target = split_features_target(processed, data_cfg["target"])

    features_train, features_test, target_train, target_test = train_test_split(
        features,
        target,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=target,
    )

    # Scale numeric columns; the scaler is fit on training data only so no
    # information from the test split leaks into training.
    numeric_cols = [
        c for c in config["preprocessing"]["numeric_columns"]
        if c in features_train.columns
    ]
    scaler = StandardScaler()
    features_train = features_train.copy()
    features_test = features_test.copy()
    features_train[numeric_cols] = scaler.fit_transform(features_train[numeric_cols])
    features_test[numeric_cols] = scaler.transform(features_test[numeric_cols])

    model = build_model(config["model"])

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=config["mlflow"].get("run_name")):
        mlflow.log_param("model_type", config["model"]["type"])
        mlflow.log_params(config["model"].get("params") or {})
        mlflow.log_param("test_size", data_cfg["test_size"])
        mlflow.log_param("random_state", data_cfg["random_state"])
        mlflow.log_param(
            "impute_strategy", config["preprocessing"]["impute_strategy"]
        )
        mlflow.log_param("data_path", data_cfg["raw_path"])
        mlflow.log_param("data_version", get_data_version(data_cfg["raw_path"]))
        mlflow.log_param("n_train_rows", len(features_train))
        mlflow.log_param("n_features", features_train.shape[1])

        model.fit(features_train, target_train)

        predictions = model.predict(features_test)
        probabilities = model.predict_proba(features_test)[:, 1]
        metrics = compute_metrics(target_test, predictions, probabilities)
        mlflow.log_metrics(metrics)

        log_model_artifact(model, features_train)

        model_dir = Path(config["output"]["model_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_dir / "churn_model.joblib")
        joblib.dump(scaler, model_dir / "scaler.joblib")

    print(f"\nRun '{config['mlflow'].get('run_name')}' finished. Test metrics:")
    for name, value in metrics.items():
        print(f"  {name:10s} {value:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the churn model")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to YAML config"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = train(config)

    failures = check_thresholds(metrics, config.get("thresholds", {}))
    if failures:
        print("\nPERFORMANCE GATE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)
    print("\nPerformance gate passed: all metrics meet their thresholds.")


if __name__ == "__main__":
    main()
