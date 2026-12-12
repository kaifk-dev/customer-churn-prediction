"""Model evaluation metrics and Matplotlib/Seaborn report figure generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class EvaluationResult:
    """Complete classification evaluation metrics and curve coordinates."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    confusion_matrix: list[list[int]]
    roc_fpr: list[float]
    roc_tpr: list[float]
    pr_precision: list[float]
    pr_recall: list[float]

    def summary_dict(self) -> dict[str, Any]:
        """Return scalar metrics and confusion matrix without dense curve arrays."""
        return {
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "roc_auc": round(self.roc_auc, 4),
            "pr_auc": round(self.pr_auc, 4),
            "confusion_matrix": self.confusion_matrix,
        }

    def full_dict(self) -> dict[str, Any]:
        """Return full serializable metrics dictionary."""
        return asdict(self)


def evaluate_predictions(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.50,
) -> EvaluationResult:
    """Compute scalar metrics, confusion matrix, ROC curve, and PR curve."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (prob_arr >= threshold).astype(int)

    acc = float(accuracy_score(y_arr, y_pred))
    prec = float(precision_score(y_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_arr, y_pred, zero_division=0))

    unique_classes = np.unique(y_arr)
    if len(unique_classes) >= 2:
        roc_auc = float(roc_auc_score(y_arr, prob_arr))
        pr_auc = float(average_precision_score(y_arr, prob_arr))
        fpr, tpr, _ = roc_curve(y_arr, prob_arr)
        pr_p, pr_r, _ = precision_recall_curve(y_arr, prob_arr)
    else:
        roc_auc = 0.5
        pr_auc = float(np.mean(y_arr))
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])
        pr_p, pr_r = np.array([1.0, pr_auc]), np.array([0.0, 1.0])

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1]).tolist()

    return EvaluationResult(
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix=[[int(v) for v in row] for row in cm],
        roc_fpr=[round(float(x), 4) for x in fpr],
        roc_tpr=[round(float(x), 4) for x in tpr],
        pr_precision=[round(float(x), 4) for x in pr_p],
        pr_recall=[round(float(x), 4) for x in pr_r],
    )


def save_evaluation_figures(
    model_results: dict[str, dict[str, Any]],
    selected_model_name: str,
    feature_importances: list[dict[str, Any]],
    figures_dir: Path,
) -> list[Path]:
    """Generate and save Matplotlib/Seaborn evaluation PNG figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Model Comparison Bar Chart (Test Set Metrics)
    names = list(model_results.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(names))
    width = 0.13

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for idx, (m_key, m_label) in enumerate(zip(metric_keys, metric_labels)):
        vals = [model_results[n]["test_metrics"][m_key] for n in names]
        ax.bar(x + (idx - 2.5) * width, vals, width, label=m_label)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test-Set Model Performance Comparison (ChurnIQ)")
    ax.legend(ncol=3, loc="upper right", frameon=True)
    fig.tight_layout()
    p1 = figures_dir / "model_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name in names:
        tm = model_results[name]["test_metrics"]
        ax.plot(tm["roc_fpr"], tm["roc_tpr"], lw=2, label=f"{name} (AUC = {tm['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Untouched Test Split")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    p2 = figures_dir / "roc_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name in names:
        tm = model_results[name]["test_metrics"]
        ax.plot(tm["pr_recall"], tm["pr_precision"], lw=2, label=f"{name} (AP = {tm['pr_auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Untouched Test Split")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p3 = figures_dir / "pr_curves.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Selected Model Confusion Matrix
    cm = np.array(model_results[selected_model_name]["test_metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title(f"Confusion Matrix — {selected_model_name}")
    fig.tight_layout()
    p4 = figures_dir / "confusion_matrix.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Top Feature Importances
    if feature_importances:
        top = feature_importances[:15][::-1]
        feat_names = [item["feature"] for item in top]
        feat_vals = [item["importance"] for item in top]
        fig, ax = plt.subplots(figsize=(8.5, 5.8))
        ax.barh(feat_names, feat_vals, color="#2563EB")
        ax.set_xlabel("Relative Importance / |Coefficient|")
        ax.set_title(f"Top 15 Churn Drivers — {selected_model_name}")
        fig.tight_layout()
        p5 = figures_dir / "feature_importance.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved.append(p5)

    return saved
