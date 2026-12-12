"""UI smoke test for the ChurnIQ Streamlit application using AppTest."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from src.data_loader import clean_telco_dataset
from src.evaluate import evaluate_predictions
from src.preprocessing import build_preprocessor, extract_features_and_target

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_dashboard_smoke_with_mocked_artifacts(
    sample_raw_telco_df: pd.DataFrame,
) -> None:
    cleaned, quality = clean_telco_dataset(sample_raw_telco_df)
    X, y = extract_features_and_target(cleaned)
    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)[:, 1]
    eval_dict = evaluate_predictions(y, probs).full_dict()

    fake_artifact = {
        "pipeline": pipe,
        "model_name": "Logistic Regression",
        "feature_importances": [{"feature": "Contract_Month-to-month", "importance": 1.2, "signed_effect": 1.2}],
        "selected_cv_metrics": {"cv_roc_auc": 0.90},
        "selected_test_metrics": eval_dict,
    }
    fake_meta = {
        "quality": quality,
        "metrics": {
            "selected_model": "Logistic Regression",
            "models": {
                "Logistic Regression": {
                    "cv_metrics": {
                        "cv_roc_auc": 0.90,
                        "cv_pr_auc": 0.85,
                        "cv_f1": 0.80,
                        "cv_precision": 0.80,
                        "cv_recall": 0.80,
                        "cv_accuracy": 0.85,
                    },
                    "test_metrics": eval_dict,
                }
            },
            "feature_importances": fake_artifact["feature_importances"],
        },
    }

    with (
        patch("src.predict.load_model_artifact", return_value=fake_artifact),
        patch("src.data_loader.load_raw_dataset", return_value=sample_raw_telco_df),
    ):
        # Clear caches before running AppTest
        import streamlit as st
        st.cache_resource.clear()
        st.cache_data.clear()

        at = AppTest.from_file(str(APP_PATH), default_timeout=20)
        at.run()
        assert not at.exception
        assert any("Customers Analyzed" in m.label for m in at.metric)
