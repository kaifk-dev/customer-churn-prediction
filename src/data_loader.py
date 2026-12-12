"""Dataset loading, schema validation, and leakage-safe data cleaning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import (
    ALL_MODEL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    REQUIRED_RAW_COLUMNS,
    TARGET_COLUMN,
)


class DatasetValidationError(ValueError):
    """Raised when an input churn dataset violates schema or integrity checks."""


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of raw data cleaning operations."""

    raw_rows: int
    cleaned_rows: int
    duplicates_removed: int
    missing_total_charges_coerced: int
    churn_positive_count: int
    churn_negative_count: int
    churn_rate_pct: float


def normalize_senior_citizen(series: pd.Series) -> pd.Series:
    """Normalize SeniorCitizen values (`0`/`1` or `No`/`Yes`) to `'No'`/`'Yes'`."""
    mapping = {
        "0": "No",
        "1": "Yes",
        "0.0": "No",
        "1.0": "Yes",
        "no": "No",
        "yes": "Yes",
        "false": "No",
        "true": "Yes",
    }
    return series.astype(str).str.strip().str.lower().map(lambda v: mapping.get(v, "No"))


def validate_columns(df: pd.DataFrame, required_columns: tuple[str, ...]) -> None:
    """Ensure all required columns are present in a DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"Dataset is missing required column(s): {', '.join(missing)}."
        )


def load_raw_dataset(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV and verify its required columns."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {csv_path}. Run `python scripts/download_data.py` first."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise DatasetValidationError("Loaded CSV dataset contains 0 rows.")
    validate_columns(df, REQUIRED_RAW_COLUMNS)
    return df


def clean_telco_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Clean raw Telco dataset without imputing across splits (avoiding data leakage)."""
    validate_columns(df, REQUIRED_RAW_COLUMNS)
    cleaned = df.copy()
    raw_rows = len(cleaned)

    # Trim whitespace across object/string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Remove exact duplicate rows or duplicate customer IDs
    cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="first").reset_index(drop=True)
    duplicates_removed = raw_rows - len(cleaned)

    # Coerce numeric columns (blank strings in TotalCharges become NaN for train-only median imputation)
    before_na_total = int(pd.to_numeric(cleaned["TotalCharges"], errors="coerce").isna().sum())
    for num_col in NUMERIC_FEATURES:
        cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    cleaned["SeniorCitizen"] = normalize_senior_citizen(cleaned["SeniorCitizen"])

    # Normalize binary target Churn -> 1 / 0
    target_map = {"yes": 1, "no": 0, "1": 1, "0": 0}
    target_norm = cleaned[TARGET_COLUMN].astype(str).str.strip().str.lower().map(target_map)
    if target_norm.isna().any():
        bad_vals = sorted(cleaned.loc[target_norm.isna(), TARGET_COLUMN].astype(str).unique().tolist())
        raise DatasetValidationError(f"Invalid target values in '{TARGET_COLUMN}': {bad_vals}")
    cleaned[TARGET_COLUMN] = target_norm.astype(int)

    pos_count = int((cleaned[TARGET_COLUMN] == 1).sum())
    neg_count = int((cleaned[TARGET_COLUMN] == 0).sum())
    churn_rate = (pos_count / len(cleaned)) * 100.0 if len(cleaned) > 0 else 0.0

    report = DataQualityReport(
        raw_rows=raw_rows,
        cleaned_rows=len(cleaned),
        duplicates_removed=duplicates_removed,
        missing_total_charges_coerced=before_na_total,
        churn_positive_count=pos_count,
        churn_negative_count=neg_count,
        churn_rate_pct=round(churn_rate, 2),
    )
    return cleaned, report


def clean_inference_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize inference DataFrames (dropping customerID/Churn if supplied)."""
    validate_columns(df, ALL_MODEL_FEATURES)
    features = df.loc[:, list(ALL_MODEL_FEATURES)].copy()

    for col in features.select_dtypes(include=["object", "string"]).columns:
        features[col] = features[col].astype(str).str.strip()

    for num_col in NUMERIC_FEATURES:
        features[num_col] = pd.to_numeric(features[num_col], errors="coerce")

    features["SeniorCitizen"] = normalize_senior_citizen(features["SeniorCitizen"])
    return features
