"""Individual and batch churn prediction, risk tiering, and retention guidance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd

from src.config import (
    HIGH_RISK_CUTOFF,
    ID_COLUMN,
    LOW_RISK_CUTOFF,
    MODEL_PATH,
)
from src.data_loader import clean_inference_features

RiskTier = Literal["Low", "Medium", "High"]


@dataclass(frozen=True)
class SinglePrediction:
    """Structured prediction output for an individual customer profile."""

    churn_probability: float
    predicted_churn: bool
    risk_tier: RiskTier
    retention_suggestions: tuple[str, ...]


def load_model_artifact(path: Path | str = MODEL_PATH) -> dict[str, Any]:
    """Load persisted Joblib model artifact."""
    model_file = Path(path)
    if not model_file.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_file}. Run `python -m src.train` first."
        )
    return joblib.load(model_file)


def classify_risk_tier(
    probability: float,
    low_cutoff: float = LOW_RISK_CUTOFF,
    high_cutoff: float = HIGH_RISK_CUTOFF,
) -> RiskTier:
    """Map churn probability [0, 1] to Low, Medium, or High risk category."""
    if probability >= high_cutoff:
        return "High"
    if probability >= low_cutoff:
        return "Medium"
    return "Low"


def build_retention_suggestions(
    profile: dict[str, Any],
    probability: float,
    risk_tier: RiskTier,
) -> tuple[str, ...]:
    """Generate data-supported retention recommendations from observed churn drivers."""
    suggestions: list[str] = []

    contract = str(profile.get("Contract", "")).strip()
    tenure = float(profile.get("tenure", 0) or 0)
    internet = str(profile.get("InternetService", "")).strip()
    tech_support = str(profile.get("TechSupport", "")).strip()
    online_security = str(profile.get("OnlineSecurity", "")).strip()
    payment = str(profile.get("PaymentMethod", "")).strip()
    monthly = float(profile.get("MonthlyCharges", 0) or 0)

    if contract == "Month-to-month":
        suggestions.append(
            "Offer a 1-year or 2-year contract upgrade incentive (annual contracts exhibit substantially lower churn in the Telco dataset)."
        )
    if tenure < 12:
        suggestions.append(
            "Schedule proactive early-tenure onboarding check-ins (first 12 months show the highest attrition concentration)."
        )
    if internet == "Fiber optic" and (tech_support == "No" or online_security == "No"):
        suggestions.append(
            "Bundle complimentary Tech Support or Online Security add-ons to reduce friction among Fiber optic subscribers."
        )
    if payment == "Electronic check":
        suggestions.append(
            "Promote automatic bank transfer or credit-card autopay enrollment with a small billing credit."
        )
    if monthly >= 75.0 and risk_tier != "Low":
        suggestions.append(
            "Review plan pricing tier or offer a multi-service loyalty discount to improve perceived value."
        )

    if not suggestions:
        if risk_tier == "Low" and probability < 0.25:
            suggestions.append(
                "Maintain standard engagement and invite the customer to loyalty referral benefits."
            )
        else:
            suggestions.append(
                "Monitor billing satisfaction and run a periodic service-quality pulse survey."
            )

    return tuple(suggestions)


def predict_single_customer(
    pipeline: Any,
    customer_profile: dict[str, Any],
    threshold: float = 0.50,
) -> SinglePrediction:
    """Predict churn probability, threshold label, risk tier, and retention actions."""
    raw_df = pd.DataFrame([customer_profile])
    features_df = clean_inference_features(raw_df)
    prob = float(pipeline.predict_proba(features_df)[0, 1])
    tier = classify_risk_tier(prob)
    predicted = prob >= threshold
    suggestions = build_retention_suggestions(customer_profile, prob, tier)

    return SinglePrediction(
        churn_probability=prob,
        predicted_churn=predicted,
        risk_tier=tier,
        retention_suggestions=suggestions,
    )


def predict_batch_dataframe(
    pipeline: Any,
    df: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Run batch churn scoring on an uploaded CSV DataFrame."""
    if df.empty:
        raise ValueError("Uploaded CSV contains 0 rows.")

    features_df = clean_inference_features(df)
    probs = pipeline.predict_proba(features_df)[:, 1]

    result_df = pd.DataFrame()
    if ID_COLUMN in df.columns:
        result_df[ID_COLUMN] = df[ID_COLUMN].astype(str)
    else:
        result_df[ID_COLUMN] = [f"CUST-{idx + 1:04d}" for idx in range(len(df))]

    result_df["Contract"] = features_df["Contract"]
    result_df["tenure"] = features_df["tenure"]
    result_df["MonthlyCharges"] = features_df["MonthlyCharges"]
    result_df["churn_probability"] = [round(float(p), 4) for p in probs]
    result_df["predicted_churn"] = ["Yes" if float(p) >= threshold else "No" for p in probs]
    result_df["risk_tier"] = [classify_risk_tier(float(p)) for p in probs]
    result_df["primary_retention_action"] = [
        build_retention_suggestions(features_df.iloc[idx].to_dict(), float(probs[idx]), result_df.iloc[idx]["risk_tier"])[0]
        for idx in range(len(df))
    ]
    return result_df
