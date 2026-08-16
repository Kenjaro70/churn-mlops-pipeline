"""Shared fixtures for the test suite."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FULL_DATA = PROJECT_ROOT / "data" / "churn.csv"
SAMPLE_DATA = PROJECT_ROOT / "data" / "sample" / "churn_sample.csv"


@pytest.fixture
def sample_df():
    """Small handcrafted frame mirroring the churn schema, with NaNs."""
    return pd.DataFrame(
        {
            "RowNumber": [1, 2, 3, 4, 5, 6],
            "CustomerId": [111, 222, 333, 444, 555, 666],
            "Surname": ["Ann", "Bob", "Cid", "Dee", "Eli", "Fay"],
            "CreditScore": [619, 608, 502, 699, 850, 645],
            "Geography": ["France", "Spain", "France", "Germany", "Spain", "France"],
            "Gender": ["Female", "Female", "Male", "Female", "Male", "Male"],
            "Age": [42, 41, 42, 39, 43, 44],
            "Tenure": [2.0, 1.0, np.nan, 1.0, np.nan, 8.0],
            "Balance": [0.0, 83807.86, 159660.8, 0.0, 125510.82, 113755.78],
            "NumOfProducts": [1, 1, 3, 2, 1, 2],
            "HasCrCard": [1, 0, 1, 0, 1, 1],
            "IsActiveMember": [1, 1, 0, 0, 1, 0],
            "EstimatedSalary": [101348.88, 112542.58, 113931.57, 93826.63, 79084.1, 149756.71],
            "Exited": [1, 0, 1, 0, 0, 1],
        }
    )


@pytest.fixture(scope="session")
def dataset():
    """Load the real dataset: full DVC-tracked file if present, otherwise
    the committed sample (used in CI where the DVC remote is unavailable)."""
    path = FULL_DATA if FULL_DATA.exists() else SAMPLE_DATA
    if not path.exists():
        pytest.fail(
            "No dataset available: run 'dvc pull' or restore data/sample/."
        )
    return pd.read_csv(path)
