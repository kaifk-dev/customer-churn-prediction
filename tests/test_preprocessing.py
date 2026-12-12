"""Unit tests for preprocessing ColumnTransformer and leakage prevention."""

import numpy as np
import pandas as pd

from src.data_loader import clean_telco_dataset
from src.preprocessing import build_preprocessor, extract_features_and_target


def test_preprocessing_excludes_id_and_imputes_without_leakage(
    sample_raw_telco_df: pd.DataFrame,
) -> None:
    cleaned, _ = clean_telco_dataset(sample_raw_telco_df)
    X, y = extract_features_and_target(cleaned)

    assert "customerID" not in X.columns
    assert len(X) == len(y)

    # Fit preprocessor ONLY on rows 1..20 (row 0 has NaN TotalCharges)
    preprocessor = build_preprocessor(scale_numeric=True)
    X_train = X.iloc[1:20]
    X_test = X.iloc[[0]]

    preprocessor.fit(X_train)
    transformed_test = preprocessor.transform(X_test)
    assert not np.isnan(transformed_test).any()

    # Unseen category in test should be encoded cleanly without error
    unseen = X.iloc[[1]].copy()
    unseen["PaymentMethod"] = "Crypto Wallet"
    transformed_unseen = preprocessor.transform(unseen)
    assert transformed_unseen.shape[1] == transformed_test.shape[1]
