"""Data preprocessing for the bank churn pipeline.

Every function returns a new dataframe and never mutates its input, so the
same raw frame can be passed through alternative pipelines safely.
"""

from pathlib import Path

import pandas as pd

VALID_IMPUTE_STRATEGIES = ("median", "mean", "mode")


def load_data(path):
    """Load the raw churn CSV.

    Raises FileNotFoundError with a hint about `dvc pull` because the
    dataset is DVC-tracked and absent from a fresh Git clone.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. If this is a fresh clone, run "
            "'dvc pull' to fetch the DVC-tracked data."
        )
    return pd.read_csv(path)


def drop_identifier_columns(df, columns):
    """Drop identifier columns (row numbers, IDs, names) that carry no signal.

    Columns already absent are ignored so the function is idempotent.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")
    present = [c for c in columns if c in df.columns]
    return df.drop(columns=present)


def fill_missing_values(df, column, strategy="median"):
    """Fill missing values in a numeric column with median, mean, or mode."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataframe")
    if strategy not in VALID_IMPUTE_STRATEGIES:
        raise ValueError(
            f"Unknown impute strategy '{strategy}'. "
            f"Expected one of {VALID_IMPUTE_STRATEGIES}"
        )
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' must be numeric to impute")

    result = df.copy()
    if strategy == "median":
        fill_value = result[column].median()
    elif strategy == "mean":
        fill_value = result[column].mean()
    else:
        fill_value = result[column].mode().iloc[0]
    result[column] = result[column].fillna(fill_value)
    return result


def encode_categoricals(df, columns):
    """One-hot encode categorical columns (drop_first avoids collinearity)."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Categorical columns not found in dataframe: {missing}")
    return pd.get_dummies(df, columns=list(columns), drop_first=True, dtype=int)


def split_features_target(df, target):
    """Split a dataframe into a feature frame and a target series."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe")
    features = df.drop(columns=[target])
    return features, df[target].copy()


def preprocess(df, config):
    """Run the full preprocessing chain defined by the config dict.

    Steps: drop identifiers -> impute missing values -> one-hot encode.
    Returns a new dataframe; the input is untouched.
    """
    prep = config["preprocessing"]
    result = drop_identifier_columns(df, prep["drop_columns"])
    result = fill_missing_values(
        result, prep["impute_column"], prep["impute_strategy"]
    )
    result = encode_categoricals(result, prep["categorical_columns"])
    return result
