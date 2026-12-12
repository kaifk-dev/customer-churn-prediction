"""Shared synthetic Telco-schema fixtures for fast, deterministic unit & UI tests."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_raw_telco_df() -> pd.DataFrame:
    rows = []
    for idx in range(30):
        is_churn = idx % 3 == 0
        rows.append(
            {
                "customerID": f"TEST-{idx:04d}",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": 1 if idx % 5 == 0 else 0,
                "Partner": "No" if is_churn else "Yes",
                "Dependents": "No" if is_churn else "Yes",
                "tenure": 0 if idx == 0 else (3 + idx if not is_churn else 1 + (idx % 6)),
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if is_churn else "DSL",
                "OnlineSecurity": "No" if is_churn else "Yes",
                "OnlineBackup": "No" if is_churn else "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No" if is_churn else "Yes",
                "StreamingTV": "Yes" if is_churn else "No",
                "StreamingMovies": "Yes" if is_churn else "No",
                "Contract": "Month-to-month" if is_churn else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if is_churn else "Bank transfer (automatic)",
                "MonthlyCharges": 85.5 if is_churn else 45.0,
                "TotalCharges": " " if idx == 0 else str((3 + idx) * (85.5 if is_churn else 45.0)),
                "Churn": "Yes" if is_churn else "No",
            }
        )
    return pd.DataFrame(rows)
