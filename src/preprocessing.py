"""Leakage-free scikit-learn ColumnTransformer preprocessing utilities."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ALL_MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN
from src.data_loader import clean_inference_features


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Construct a scikit-learn ColumnTransformer for Telco churn features."""
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("cat", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def extract_features_and_target(
    cleaned_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model input features (excluding customerID) and binary target `Churn`."""
    X = clean_inference_features(cleaned_df)
    if TARGET_COLUMN not in cleaned_df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in DataFrame.")
    y = cleaned_df[TARGET_COLUMN].astype(int)
    return X.loc[:, list(ALL_MODEL_FEATURES)], y
