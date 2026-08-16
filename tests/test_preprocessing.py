"""Unit tests for src.preprocess."""

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    drop_identifier_columns,
    encode_categoricals,
    fill_missing_values,
    split_features_target,
)


def test_fill_missing_values_median(sample_df):
    result = fill_missing_values(sample_df, "Tenure", "median")
    expected_median = sample_df["Tenure"].median()
    filled = result.loc[sample_df["Tenure"].isna(), "Tenure"]
    assert (filled == expected_median).all()


def test_fill_missing_values_leaves_no_nans(sample_df):
    result = fill_missing_values(sample_df, "Tenure", "median")
    assert result["Tenure"].isna().sum() == 0


def test_fill_missing_values_mean_strategy(sample_df):
    result = fill_missing_values(sample_df, "Tenure", "mean")
    expected_mean = sample_df["Tenure"].mean()
    filled = result.loc[sample_df["Tenure"].isna(), "Tenure"]
    assert np.allclose(filled, expected_mean)


def test_fill_missing_values_invalid_strategy_raises(sample_df):
    with pytest.raises(ValueError, match="Unknown impute strategy"):
        fill_missing_values(sample_df, "Tenure", "magic")


def test_fill_missing_values_unknown_column_raises(sample_df):
    with pytest.raises(ValueError, match="not found"):
        fill_missing_values(sample_df, "NoSuchColumn", "median")


def test_fill_missing_values_non_numeric_column_raises(sample_df):
    with pytest.raises(ValueError, match="must be numeric"):
        fill_missing_values(sample_df, "Geography", "median")


def test_fill_missing_values_rejects_non_dataframe():
    with pytest.raises(TypeError):
        fill_missing_values([1, 2, 3], "Tenure", "median")


def test_encode_categoricals_creates_dummies(sample_df):
    result = encode_categoricals(sample_df, ["Geography", "Gender"])
    assert "Geography_Germany" in result.columns
    assert "Geography_Spain" in result.columns
    assert "Gender_Male" in result.columns
    # drop_first: the reference categories must not appear
    assert "Geography_France" not in result.columns
    assert "Gender_Female" not in result.columns


def test_encode_categoricals_removes_original_columns(sample_df):
    result = encode_categoricals(sample_df, ["Geography", "Gender"])
    assert "Geography" not in result.columns
    assert "Gender" not in result.columns


def test_encode_categoricals_dummy_values_are_binary(sample_df):
    result = encode_categoricals(sample_df, ["Geography", "Gender"])
    for col in ("Geography_Germany", "Geography_Spain", "Gender_Male"):
        assert set(result[col].unique()) <= {0, 1}


def test_encode_categoricals_missing_column_raises(sample_df):
    with pytest.raises(ValueError, match="not found"):
        encode_categoricals(sample_df, ["Geography", "NoSuchColumn"])


def test_drop_identifier_columns(sample_df):
    result = drop_identifier_columns(sample_df, ["RowNumber", "CustomerId", "Surname"])
    assert not {"RowNumber", "CustomerId", "Surname"} & set(result.columns)
    # ignores columns that are already absent
    again = drop_identifier_columns(result, ["RowNumber"])
    assert again.shape == result.shape


def test_functions_do_not_modify_original(sample_df):
    original = sample_df.copy(deep=True)
    fill_missing_values(sample_df, "Tenure", "median")
    encode_categoricals(sample_df, ["Geography", "Gender"])
    drop_identifier_columns(sample_df, ["RowNumber"])
    split_features_target(sample_df, "Exited")
    pd.testing.assert_frame_equal(sample_df, original)


def test_split_features_target(sample_df):
    features, target = split_features_target(sample_df, "Exited")
    assert "Exited" not in features.columns
    assert len(features) == len(target) == len(sample_df)
    with pytest.raises(ValueError, match="Target column"):
        split_features_target(sample_df, "NoSuchTarget")
