"""Data validation tests against the real dataset (or its committed sample)."""

EXPECTED_COLUMNS = {
    "RowNumber",
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
}


def test_expected_columns_present(dataset):
    assert EXPECTED_COLUMNS <= set(dataset.columns), (
        f"Missing columns: {EXPECTED_COLUMNS - set(dataset.columns)}"
    )


def test_target_contains_only_expected_values(dataset):
    assert set(dataset["Exited"].dropna().unique()) <= {0, 1}
    # the target itself must never be missing
    assert dataset["Exited"].isna().sum() == 0


def test_numeric_features_within_expected_ranges(dataset):
    assert dataset["CreditScore"].between(300, 900).all()
    assert dataset["Age"].between(18, 100).all()
    assert dataset["Tenure"].dropna().between(0, 15).all()
    assert (dataset["Balance"] >= 0).all()
    assert dataset["NumOfProducts"].between(1, 4).all()
    assert (dataset["EstimatedSalary"] >= 0).all()


def test_categorical_features_have_expected_values(dataset):
    assert set(dataset["Geography"].dropna().unique()) <= {
        "France",
        "Germany",
        "Spain",
    }
    assert set(dataset["Gender"].dropna().unique()) <= {"Female", "Male"}


def test_dataset_is_large_enough(dataset):
    assert len(dataset) >= 1000
    assert dataset.shape[1] >= 8
