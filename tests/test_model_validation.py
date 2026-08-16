"""Model validation tests: train on a small sample and sanity-check output."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.preprocess import (
    drop_identifier_columns,
    encode_categoricals,
    fill_missing_values,
    split_features_target,
)


@pytest.fixture(scope="module")
def trained_model_and_split(request):
    """Train a small RF on (a sample of) the real dataset."""
    dataset = request.getfixturevalue("dataset")
    df = dataset.sample(n=min(len(dataset), 1500), random_state=42)
    df = drop_identifier_columns(df, ["RowNumber", "CustomerId", "Surname"])
    df = fill_missing_values(df, "Tenure", "median")
    df = encode_categoricals(df, ["Geography", "Gender"])
    features, target = split_features_target(df, "Exited")

    features_train, features_test, target_train, target_test = train_test_split(
        features, target, test_size=0.3, random_state=42, stratify=target
    )
    model = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=42
    )
    model.fit(features_train, target_train)
    return model, features_test, target_test


def test_model_predictions_have_correct_type_and_shape(trained_model_and_split):
    model, features_test, _ = trained_model_and_split
    predictions = model.predict(features_test)

    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == (len(features_test),)
    assert set(np.unique(predictions)) <= {0, 1}

    probabilities = model.predict_proba(features_test)
    assert probabilities.shape == (len(features_test), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_model_meets_minimum_performance(trained_model_and_split):
    from sklearn.metrics import accuracy_score, roc_auc_score

    model, features_test, target_test = trained_model_and_split
    predictions = model.predict(features_test)
    probabilities = model.predict_proba(features_test)[:, 1]

    # Majority class is ~80%, so these floors catch a broken model while
    # staying achievable on a 1,500-row sample.
    assert accuracy_score(target_test, predictions) >= 0.75
    assert roc_auc_score(target_test, probabilities) >= 0.70
