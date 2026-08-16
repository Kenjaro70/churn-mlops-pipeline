"""Model evaluation: metric computation and performance-gate checks."""

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_proba=None):
    """Return the standard classification metrics for a churn model.

    F1 is the primary metric because the target is imbalanced (~20% churn).
    """
    metrics = {
        "f1": f1_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics


def check_thresholds(metrics, thresholds):
    """Compare metrics against minimum thresholds.

    Returns a list of human-readable failure strings; empty means all
    gates passed. Threshold keys with no matching metric are reported as
    failures rather than silently skipped.
    """
    failures = []
    for name, minimum in thresholds.items():
        if name not in metrics:
            failures.append(f"{name}: metric was not computed (required >= {minimum})")
        elif metrics[name] < minimum:
            failures.append(f"{name}: {metrics[name]:.4f} < required {minimum}")
    return failures
