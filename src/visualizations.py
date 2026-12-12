"""Interactive Plotly chart builders for the ChurnIQ Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_churn_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["Churn"].map({0: "Retained", 1: "Churned"}).value_counts().reset_index()
    counts.columns = ["Status", "Customers"]
    fig = px.pie(
        counts,
        names="Status",
        values="Customers",
        hole=0.45,
        color="Status",
        color_discrete_map={"Retained": "#2563EB", "Churned": "#EF4444"},
        title="Customer Churn Distribution",
    )
    fig.update_layout(margin={"l": 16, "r": 16, "t": 44, "b": 16}, height=340)
    return fig


def plot_categorical_churn_rate(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    grouped = (
        df.groupby(column, observed=False)["Churn"]
        .agg(total="count", churn_rate=lambda s: float(np.mean(s) * 100.0))
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    fig = px.bar(
        grouped,
        x=column,
        y="churn_rate",
        text=grouped["churn_rate"].map(lambda v: f"{v:.1f}%"),
        color="churn_rate",
        color_continuous_scale="Blues",
        title=title,
        labels={"churn_rate": "Churn Rate (%)"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        coloraxis_showscale=False,
        yaxis_range=[0, max(55.0, float(grouped["churn_rate"].max()) + 12.0)],
        margin={"l": 16, "r": 16, "t": 44, "b": 16},
        height=350,
    )
    return fig


def plot_numeric_distribution(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    plot_df = df.copy()
    plot_df["Churn Status"] = plot_df["Churn"].map({0: "Retained", 1: "Churned"})
    fig = px.histogram(
        plot_df,
        x=column,
        color="Churn Status",
        barmode="overlay",
        nbins=30,
        opacity=0.65,
        color_discrete_map={"Retained": "#2563EB", "Churned": "#EF4444"},
        title=title,
    )
    fig.update_layout(margin={"l": 16, "r": 16, "t": 44, "b": 16}, height=350)
    return fig


def plot_model_comparison(models_dict: dict[str, dict[str, Any]]) -> go.Figure:
    rows = []
    for name, info in models_dict.items():
        tm = info["test_metrics"]
        for key, label in [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1-Score"),
            ("roc_auc", "ROC-AUC"),
            ("pr_auc", "PR-AUC"),
        ]:
            rows.append({"Model": name, "Metric": label, "Score": tm[key]})
    comp_df = pd.DataFrame(rows)
    fig = px.bar(
        comp_df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Test-Set Model Performance Comparison",
    )
    fig.update_layout(yaxis_range=[0, 1.05], margin={"l": 16, "r": 16, "t": 44, "b": 16}, height=380)
    return fig


def plot_roc_curves(models_dict: dict[str, dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    for name, info in models_dict.items():
        tm = info["test_metrics"]
        fig.add_trace(
            go.Scatter(
                x=tm["roc_fpr"],
                y=tm["roc_tpr"],
                mode="lines",
                name=f"{name} (AUC={tm['roc_auc']:.3f})",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance (0.500)",
            line={"dash": "dash", "color": "gray"},
        )
    )
    fig.update_layout(
        title="ROC Curves (Test Set)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        margin={"l": 16, "r": 16, "t": 44, "b": 16},
        height=360,
    )
    return fig


def plot_pr_curves(models_dict: dict[str, dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    for name, info in models_dict.items():
        tm = info["test_metrics"]
        fig.add_trace(
            go.Scatter(
                x=tm["pr_recall"],
                y=tm["pr_precision"],
                mode="lines",
                name=f"{name} (AP={tm['pr_auc']:.3f})",
            )
        )
    fig.update_layout(
        title="Precision-Recall Curves (Test Set)",
        xaxis_title="Recall",
        yaxis_title="Precision",
        margin={"l": 16, "r": 16, "t": 44, "b": 16},
        height=360,
    )
    return fig


def plot_confusion_matrix_fig(cm: list[list[int]], model_name: str) -> go.Figure:
    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted Retained (0)", "Predicted Churned (1)"],
        y=["Actual Retained (0)", "Actual Churned (1)"],
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {model_name}",
    )
    fig.update_layout(coloraxis_showscale=False, margin={"l": 16, "r": 16, "t": 44, "b": 16}, height=350)
    return fig


def plot_feature_importance_fig(importances: list[dict[str, Any]], model_name: str) -> go.Figure:
    top = list(reversed(importances[:15]))
    df = pd.DataFrame(top)
    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top 15 Feature Importances — {model_name}",
        labels={"importance": "Importance / |Coefficient|", "feature": "Feature"},
    )
    fig.update_traces(marker_color="#2563EB")
    fig.update_layout(margin={"l": 16, "r": 16, "t": 44, "b": 16}, height=420)
    return fig


def plot_probability_gauge(probability: float, risk_tier: str, threshold: float) -> go.Figure:
    bar_color = "#EF4444" if risk_tier == "High" else "#F59E0B" if risk_tier == "Medium" else "#10B981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100.0, 1),
            number={"suffix": "%"},
            title={"text": f"Estimated Churn Probability ({risk_tier} Risk)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 35], "color": "#ECFDF5"},
                    {"range": [35, 65], "color": "#FFFBEB"},
                    {"range": [65, 100], "color": "#FEF2F2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 48, "b": 16}, height=280)
    return fig
