"""Unit tests for evaluation metrics and figure generation."""

from pathlib import Path

import pytest

from src.evaluate import evaluate_predictions, save_evaluation_figures


def test_evaluate_predictions_metrics_and_confusion_matrix() -> None:
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.4, 0.6, 0.9]
    res = evaluate_predictions(y_true, y_prob, threshold=0.5)

    assert res.accuracy == pytest.approx(1.0)
    assert res.precision == pytest.approx(1.0)
    assert res.recall == pytest.approx(1.0)
    assert res.f1 == pytest.approx(1.0)
    assert res.roc_auc == pytest.approx(1.0)
    assert res.pr_auc == pytest.approx(1.0)
    assert res.confusion_matrix == [[2, 0], [0, 2]]


def test_save_evaluation_figures_writes_pngs(tmp_path: Path) -> None:
    res = evaluate_predictions([0, 0, 1, 1], [0.2, 0.3, 0.7, 0.85], threshold=0.5).full_dict()
    models = {
        "Dummy Baseline": {"test_metrics": res},
        "Logistic Regression": {"test_metrics": res},
    }
    importances = [{"feature": "Contract_Month-to-month", "importance": 0.85, "signed_effect": 0.85}]

    paths = save_evaluation_figures(
        model_results=models,
        selected_model_name="Logistic Regression",
        feature_importances=importances,
        figures_dir=tmp_path,
    )
    assert len(paths) == 5
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
