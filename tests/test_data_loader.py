"""Unit tests for dataset loading, schema validation, and cleaning."""

import pandas as pd
import pytest

from src.data_loader import DatasetValidationError, clean_inference_features, clean_telco_dataset


def test_clean_telco_dataset_handles_whitespace_and_duplicates(
    sample_raw_telco_df: pd.DataFrame,
) -> None:
    df_with_dup = pd.concat([sample_raw_telco_df, sample_raw_telco_df.iloc[[1]]], ignore_index=True)
    cleaned, report = clean_telco_dataset(df_with_dup)

    assert report.raw_rows == 31
    assert report.duplicates_removed == 1
    assert report.cleaned_rows == 30
    assert report.missing_total_charges_coerced == 1
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert set(cleaned["SeniorCitizen"].unique()).issubset({"No", "Yes"})
    assert set(cleaned["Churn"].unique()) == {0, 1}


def test_missing_required_column_raises_validation_error(
    sample_raw_telco_df: pd.DataFrame,
) -> None:
    broken = sample_raw_telco_df.drop(columns=["Contract"])
    with pytest.raises(DatasetValidationError, match="Contract"):
        clean_telco_dataset(broken)


def test_invalid_target_value_raises_validation_error(
    sample_raw_telco_df: pd.DataFrame,
) -> None:
    broken = sample_raw_telco_df.copy()
    broken.loc[0, "Churn"] = "Maybe"
    with pytest.raises(DatasetValidationError, match="Invalid target"):
        clean_telco_dataset(broken)


def test_clean_inference_features_drops_id_and_target(
    sample_raw_telco_df: pd.DataFrame,
) -> None:
    features = clean_inference_features(sample_raw_telco_df)
    assert "customerID" not in features.columns
    assert "Churn" not in features.columns
    assert features.shape[0] == 30
