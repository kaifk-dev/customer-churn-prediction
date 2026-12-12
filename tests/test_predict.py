"""Unit tests for single & batch predictions, risk tiers, and retention guidance."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_loader import DatasetValidationError, clean_telco_dataset
from src.predict import (
    classify_risk_tier,
    predict_batch_dataframe,
    predict_single_customer,
)
from src.preprocessing import build_preprocessor, extract_features_and_target


def _fit_mini_pipeline(sample_raw_telco_df: pd.DataFrame) -> Pipeline:
    cleaned, _ = clean_telco_dataset(sample_raw_telco_df)
    X, y = extract_features_and_target(cleaned)
    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(X, y)
    return pipe


def test_risk_tier_classification() -> None:
    assert classify_risk_tier(0.15) == "Low"
    assert classify_risk_tier(0.50) == "Medium"
    assert classify_risk_tier(0.80) == "High"


def test_single_and_batch_prediction_plus_validation(
    sample_raw_telco_df: pd.DataFrame,
) -> None:
    pipe = _fit_mini_pipeline(sample_raw_telco_df)
    sample_row = sample_raw_telco_df.drop(columns=["customerID", "Churn"]).iloc[0].to_dict()

    single = predict_single_customer(pipe, sample_row, threshold=0.5)
    assert 0.0 <= single.churn_probability <= 1.0
    assert single.risk_tier in {"Low", "Medium", "High"}
    assert len(single.retention_suggestions) >= 1

    batch = predict_batch_dataframe(pipe, sample_raw_telco_df.drop(columns=["Churn"]).head(5))
    assert len(batch) == 5
    assert {"customerID", "churn_probability", "predicted_churn", "risk_tier", "primary_retention_action"}.issubset(
        set(batch.columns)
    )

    with pytest.raises(DatasetValidationError):
        predict_batch_dataframe(pipe, pd.DataFrame([{"tenure": 5}]))
