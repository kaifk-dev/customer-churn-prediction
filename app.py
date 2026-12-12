"""ChurnIQ — Customer Churn Prediction & Analytics Streamlit Dashboard."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    ALL_MODEL_FEATURES,
    DATASET_ATTRIBUTION,
    DEFAULT_RISK_THRESHOLD,
    METRICS_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
)
from src.data_loader import DatasetValidationError, clean_telco_dataset, load_raw_dataset
from src.predict import load_model_artifact, predict_batch_dataframe, predict_single_customer
from src.visualizations import (
    plot_categorical_churn_rate,
    plot_churn_distribution,
    plot_confusion_matrix_fig,
    plot_feature_importance_fig,
    plot_model_comparison,
    plot_numeric_distribution,
    plot_pr_curves,
    plot_probability_gauge,
    plot_roc_curves,
)

_CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1240px;
}
.kpi-banner {
    padding: 1rem 1.25rem;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
    margin-bottom: 1rem;
}
.disclaimer-box {
    padding: 0.75rem 1rem;
    border-radius: 10px;
    border-left: 4px solid #2563EB;
    background: #EFF6FF;
    color: #1E3A8A;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}
</style>
"""


@st.cache_resource(show_spinner="Loading trained ChurnIQ model artifact...")
def _cached_artifact() -> dict[str, Any]:
    return load_model_artifact(MODEL_PATH)


@st.cache_data(show_spinner="Loading Telco Customer Churn dataset...")
def _cached_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = load_raw_dataset(RAW_DATA_PATH)
    cleaned, quality = clean_telco_dataset(raw)
    metrics_payload = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    return cleaned, {"quality": quality, "metrics": metrics_payload}


def _render_overview_tab(df: pd.DataFrame, metrics_payload: dict[str, Any], artifact: dict[str, Any]) -> None:
    st.subheader("Executive Overview & Dataset KPIs")
    churn_rate = float(df["Churn"].mean() * 100.0)
    avg_tenure = float(df["tenure"].mean())
    avg_monthly = float(df["MonthlyCharges"].mean())
    selected_name = artifact["model_name"]
    selected_tm = artifact["selected_test_metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Customers Analyzed", f"{len(df):,}")
    c2.metric("Overall Churn Rate", f"{churn_rate:.1f}%")
    c3.metric("Avg. Tenure", f"{avg_tenure:.1f} mo")
    c4.metric("Avg. Monthly Charge", f"${avg_monthly:.2f}")
    c5.metric(f"{selected_name} ROC-AUC", f"{selected_tm['roc_auc']:.3f}")

    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Demonstration Notice:</strong> ChurnIQ predictions and risk tiers are statistical estimates "
        "produced by a demonstration model trained on historical IBM Telco sample data—not guaranteed future outcomes."
        "</div>",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_churn_distribution(df), use_container_width=True)
    with col_right:
        st.plotly_chart(
            plot_categorical_churn_rate(df, "Contract", "Churn Rate by Contract Type"),
            use_container_width=True,
        )

    st.subheader("Key Business Takeaways from the Dataset")
    st.markdown(
        "- **Contract Commitment:** Month-to-month contracts show substantially higher churn than 1-year or 2-year agreements.\n"
        "- **Early Tenure Risk:** Attrition is concentrated among newer customers within their first 12 months.\n"
        "- **Service & Payment Signals:** Fiber optic plans without Tech Support/Online Security and Electronic Check billing correlate with elevated churn rates."
    )


def _render_eda_tab(df: pd.DataFrame) -> None:
    st.subheader("Interactive Exploratory Data Analysis")

    col1, col2 = st.columns(2)
    with col1:
        cat_col = st.selectbox(
            "Inspect Categorical Churn Driver",
            options=[
                "Contract",
                "InternetService",
                "PaymentMethod",
                "TechSupport",
                "OnlineSecurity",
                "SeniorCitizen",
                "PaperlessBilling",
                "Partner",
                "Dependents",
            ],
            index=0,
        )
        st.plotly_chart(
            plot_categorical_churn_rate(df, cat_col, f"Churn Rate by {cat_col}"),
            use_container_width=True,
        )
    with col2:
        num_col = st.selectbox(
            "Inspect Numerical Distribution by Churn",
            options=["tenure", "MonthlyCharges", "TotalCharges"],
            index=0,
        )
        st.plotly_chart(
            plot_numeric_distribution(df.dropna(subset=[num_col]), num_col, f"{num_col} Distribution vs Churn"),
            use_container_width=True,
        )

    st.subheader("Filtered Segment Preview")
    contract_filter = st.multiselect(
        "Filter by Contract Type",
        options=sorted(df["Contract"].unique().tolist()),
        default=sorted(df["Contract"].unique().tolist()),
    )
    filtered = df[df["Contract"].isin(contract_filter)] if contract_filter else df
    st.caption(f"Showing {len(filtered):,} matching records · Segment churn rate: {filtered['Churn'].mean() * 100:.1f}%")
    st.dataframe(
        filtered[["customerID", "Contract", "tenure", "InternetService", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"]].head(25),
        use_container_width=True,
    )


def _render_model_performance_tab(metrics_payload: dict[str, Any], artifact: dict[str, Any]) -> None:
    st.subheader("Model Comparison & Evaluation Metrics (Untouched Test Split)")
    models_dict = metrics_payload.get("models", {})
    if not models_dict:
        st.warning("Evaluation report `reports/metrics.json` not found. Run `python -m src.train`.")
        return

    rows = []
    for name, info in models_dict.items():
        cv_m = info["cv_metrics"]
        tm = info["test_metrics"]
        rows.append(
            {
                "Model": name + (" (Selected)" if name == artifact["model_name"] else ""),
                "CV ROC-AUC": cv_m["cv_roc_auc"],
                "Test Accuracy": tm["accuracy"],
                "Test Precision": tm["precision"],
                "Test Recall": tm["recall"],
                "Test F1": tm["f1"],
                "Test ROC-AUC": tm["roc_auc"],
                "Test PR-AUC": tm["pr_auc"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.plotly_chart(plot_model_comparison(models_dict), use_container_width=True)

    roc_col, pr_col = st.columns(2)
    with roc_col:
        st.plotly_chart(plot_roc_curves(models_dict), use_container_width=True)
    with pr_col:
        st.plotly_chart(plot_pr_curves(models_dict), use_container_width=True)

    cm_col, fi_col = st.columns(2)
    with cm_col:
        inspect_model = st.selectbox(
            "Confusion Matrix Model",
            options=list(models_dict.keys()),
            index=list(models_dict.keys()).index(artifact["model_name"]),
        )
        cm = models_dict[inspect_model]["test_metrics"]["confusion_matrix"]
        st.plotly_chart(plot_confusion_matrix_fig(cm, inspect_model), use_container_width=True)
    with fi_col:
        importances = metrics_payload.get("feature_importances", [])
        if importances:
            st.plotly_chart(
                plot_feature_importance_fig(importances, artifact["model_name"]),
                use_container_width=True,
            )


def _render_single_prediction_tab(artifact: dict[str, Any], threshold: float) -> None:
    st.subheader("Individual Customer Churn Risk Estimator")
    st.caption(
        "Adjust customer attributes below to estimate churn probability and inspect data-supported retention actions."
    )

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=6)
            monthly = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=82.5, step=1.0)
            total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(max(1, tenure) * monthly), step=10.0)
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with c2:
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])

        with c3:
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])

        submitted = st.form_submit_button("Predict Customer Churn Risk", type="primary", use_container_width=True)

    profile = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_prot,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    if submitted or "last_single_prediction" not in st.session_state:
        pred = predict_single_customer(artifact["pipeline"], profile, threshold=threshold)
        st.session_state.last_single_prediction = pred
        st.session_state.last_single_profile = profile

    pred = st.session_state.last_single_prediction
    g_col, info_col = st.columns([1, 1.3])
    with g_col:
        st.plotly_chart(
            plot_probability_gauge(pred.churn_probability, pred.risk_tier, threshold),
            use_container_width=True,
        )
    with info_col:
        st.markdown(f"### Risk Category: **{pred.risk_tier} Risk**")
        st.write(
            f"**Decision at threshold {threshold:.0%}:** "
            f"{'Likely to Churn (Action Recommended)' if pred.predicted_churn else 'Likely to Retain'}"
        )
        st.markdown("**Data-Supported Retention Suggestions:**")
        for action in pred.retention_suggestions:
            st.markdown(f"- {action}")


def _render_batch_prediction_tab(df: pd.DataFrame, artifact: dict[str, Any], threshold: float) -> None:
    st.subheader("Batch Customer Churn Scoring (CSV Upload)")
    st.caption(
        "Upload a CSV file containing the required Telco customer columns, or download a sample batch CSV to test immediately."
    )

    sample_csv = df.drop(columns=["Churn"]).head(15).to_csv(index=False)
    st.download_button(
        label="Download Sample Input CSV (15 Rows)",
        data=sample_csv,
        file_name="sample_customers_batch.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            scored = predict_batch_dataframe(artifact["pipeline"], batch_df, threshold=threshold)
        except (DatasetValidationError, ValueError, Exception) as exc:
            st.error(f"Could not score uploaded CSV: {exc}")
            return

        high_count = int((scored["risk_tier"] == "High").sum())
        med_count = int((scored["risk_tier"] == "Medium").sum())
        low_count = int((scored["risk_tier"] == "Low").sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Rows Scored", len(scored))
        k2.metric("High Risk (>=65%)", high_count)
        k3.metric("Medium Risk (35–65%)", med_count)
        k4.metric("Low Risk (<35%)", low_count)

        st.dataframe(scored, use_container_width=True)
        st.download_button(
            label="Download Prediction Results CSV",
            data=scored.to_csv(index=False),
            file_name="churniq_batch_predictions.csv",
            mime="text/csv",
            type="primary",
        )


def _render_model_info_tab(metrics_payload: dict[str, Any], artifact: dict[str, Any]) -> None:
    st.subheader("Model Documentation, Assumptions & Limitations")
    st.markdown(
        f"""
        - **Selected Pipeline:** `{artifact['model_name']}` (selected strictly via 5-fold Stratified CV ROC-AUC on the training split).
        - **Dataset Attribution:** {DATASET_ATTRIBUTION}.
        - **Leakage Prevention:** `customerID` is excluded from model features; `SimpleImputer(strategy="median")` and `OneHotEncoder(handle_unknown="ignore")` live inside the `ColumnTransformer` fitted on training folds only.
        - **Risk Tiers:** `Low` (`< 35%`), `Medium` (`35%–65%`), `High` (`>= 65%`), paired with an adjustable decision threshold for precision/recall trade-offs.
        - **Limitations:** Trained on a single historical telecommunications snapshot (7,043 records); probabilities represent pattern-based estimates rather than causal guarantees and require periodic recalibration if applied to a new customer base.
        """
    )
    with st.expander("Required Input Feature Columns"):
        st.code(", ".join(ALL_MODEL_FEATURES))


def main() -> None:
    st.set_page_config(
        page_title="ChurnIQ — Customer Churn Prediction & Analytics",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    try:
        artifact = _cached_artifact()
        df, meta = _cached_dataset()
    except Exception as exc:
        st.error(
            f"Initialization error: {exc}. Ensure `python scripts/download_data.py` and `python -m src.train` have been executed."
        )
        st.stop()

    metrics_payload = meta["metrics"]

    with st.sidebar:
        st.header("ChurnIQ Controls")
        threshold = st.slider(
            "Classification Risk Threshold",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_RISK_THRESHOLD,
            step=0.05,
            help="Customers at or above this probability are flagged as predicted churners.",
        )
        st.caption(
            f"**Selected Model:** {artifact['model_name']}  \n"
            "**Risk Tiers:** Low (<35%) · Medium (35–65%) · High (>=65%)"
        )
        st.divider()
        st.caption(f"Source: {DATASET_ATTRIBUTION}")

    st.title("📊 ChurnIQ — Customer Churn Analytics & Prediction")
    st.caption("End-to-end exploratory analysis, scikit-learn model comparison, and individual/batch churn risk scoring.")

    tab_overview, tab_eda, tab_perf, tab_single, tab_batch, tab_info = st.tabs(
        [
            "Executive Overview",
            "Exploratory Analysis",
            "Model Performance",
            "Single Prediction",
            "Batch CSV Scoring",
            "Model & Limitations",
        ]
    )

    with tab_overview:
        _render_overview_tab(df, metrics_payload, artifact)
    with tab_eda:
        _render_eda_tab(df)
    with tab_perf:
        _render_model_performance_tab(metrics_payload, artifact)
    with tab_single:
        _render_single_prediction_tab(artifact, threshold)
    with tab_batch:
        _render_batch_prediction_tab(df, artifact, threshold)
    with tab_info:
        _render_model_info_tab(metrics_payload, artifact)


if __name__ == "__main__":
    main()
