"""End-to-end leakage-free model training, CV tuning, selection, and persistence."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    CV_FOLDS,
    DATASET_ATTRIBUTION,
    DEFAULT_RISK_THRESHOLD,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
)
from src.data_loader import clean_telco_dataset, load_raw_dataset
from src.evaluate import evaluate_predictions, save_evaluation_figures
from src.preprocessing import build_preprocessor, extract_features_and_target


def extract_feature_importances(pipeline: Pipeline, top_n: int = 20) -> list[dict[str, Any]]:
    """Extract sorted feature importances or absolute coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["classifier"]

    try:
        raw_names = preprocessor.get_feature_names_out()
        feature_names = [str(n) for n in raw_names]
    except Exception:
        return []

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        signed = importances
    elif hasattr(estimator, "coef_"):
        coefs = np.asarray(estimator.coef_[0], dtype=float)
        importances = np.abs(coefs)
        signed = coefs
    else:
        return []

    order = np.argsort(importances)[::-1][:top_n]
    return [
        {
            "feature": feature_names[idx],
            "importance": round(float(importances[idx]), 5),
            "signed_effect": round(float(signed[idx]), 5),
        }
        for idx in order
    ]


def train_and_evaluate(
    data_path: Path = RAW_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run the full stratified split, CV tuning, selection, test evaluation, and saving."""
    raw_df = load_raw_dataset(data_path)
    cleaned_df, quality_report = clean_telco_dataset(raw_df)
    X, y = extract_features_and_target(cleaned_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "accuracy": "accuracy",
    }

    candidates: dict[str, dict[str, Any]] = {
        "Dummy Baseline": {
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    ("classifier", DummyClassifier(strategy="most_frequent")),
                ]
            ),
            "param_grid": None,
            "use_sample_weight": False,
        },
        "Logistic Regression": {
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1500,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
            },
            "use_sample_weight": False,
        },
        "Random Forest": {
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [6, 10, 14],
                "classifier__min_samples_leaf": [2, 5],
            },
            "use_sample_weight": False,
        },
        "Gradient Boosting": {
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        GradientBoostingClassifier(random_state=RANDOM_STATE),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 180],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
            "use_sample_weight": True,
        },
    }

    sample_weights_train = compute_sample_weight(class_weight="balanced", y=y_train)
    fitted_pipelines: dict[str, Pipeline] = {}
    results_report: dict[str, dict[str, Any]] = {}

    for name, spec in candidates.items():
        base_pipe: Pipeline = spec["pipeline"]
        grid = spec["param_grid"]
        fit_kwargs = (
            {"classifier__sample_weight": sample_weights_train}
            if spec["use_sample_weight"]
            else {}
        )

        if grid is not None:
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=grid,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train, **fit_kwargs)
            best_estimator = search.best_estimator_
            best_params = search.best_params_
        else:
            best_estimator = base_pipe
            best_estimator.fit(X_train, y_train)
            best_params = {}

        # Compute full 5-fold CV metrics on training split for fair model comparison
        cv_scores = cross_validate(
            best_estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            params=fit_kwargs if fit_kwargs else None,
            n_jobs=-1,
        )
        cv_summary = {
            "cv_roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_pr_auc": round(float(np.mean(cv_scores["test_pr_auc"])), 4),
            "cv_f1": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_precision": round(float(np.mean(cv_scores["test_precision"])), 4),
            "cv_recall": round(float(np.mean(cv_scores["test_recall"])), 4),
            "cv_accuracy": round(float(np.mean(cv_scores["test_accuracy"])), 4),
        }

        # Final evaluation on untouched test split
        test_probs = best_estimator.predict_proba(X_test)[:, 1]
        test_eval = evaluate_predictions(y_test, test_probs, threshold=DEFAULT_RISK_THRESHOLD)

        fitted_pipelines[name] = best_estimator
        results_report[name] = {
            "best_params": best_params,
            "cv_metrics": cv_summary,
            "test_metrics": test_eval.full_dict(),
        }

    # Select model strictly using training-fold CV ROC-AUC (never test metrics!)
    non_dummy = [n for n in results_report if n != "Dummy Baseline"]
    selected_name = max(
        non_dummy,
        key=lambda n: (
            results_report[n]["cv_metrics"]["cv_roc_auc"],
            results_report[n]["cv_metrics"]["cv_pr_auc"],
        ),
    )
    selected_pipeline = fitted_pipelines[selected_name]
    feature_importances = extract_feature_importances(selected_pipeline, top_n=20)

    # Persist selected model artifact
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": selected_pipeline,
        "model_name": selected_name,
        "feature_importances": feature_importances,
        "selected_cv_metrics": results_report[selected_name]["cv_metrics"],
        "selected_test_metrics": results_report[selected_name]["test_metrics"],
    }
    joblib.dump(artifact, model_path)

    # Generate figures & JSON report
    save_evaluation_figures(
        model_results=results_report,
        selected_model_name=selected_name,
        feature_importances=feature_importances,
        figures_dir=figures_dir,
    )

    payload: dict[str, Any] = {
        "dataset_attribution": DATASET_ATTRIBUTION,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds": CV_FOLDS,
        "selection_criterion": "5-fold Stratified CV ROC-AUC (training split only)",
        "selected_model": selected_name,
        "data_quality": asdict(quality_report),
        "models": results_report,
        "feature_importances": feature_importances,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    report = train_and_evaluate()
    selected = report["selected_model"]
    print(f"Training complete. Selected model (via CV ROC-AUC): {selected}")
    for name, info in report["models"].items():
        cv_m = info["cv_metrics"]
        tm = info["test_metrics"]
        print(
            f"  {name:20s} | CV ROC-AUC: {cv_m['cv_roc_auc']:.4f} | "
            f"Test Acc: {tm['accuracy']:.4f} | Prec: {tm['precision']:.4f} | "
            f"Rec: {tm['recall']:.4f} | F1: {tm['f1']:.4f} | "
            f"ROC-AUC: {tm['roc_auc']:.4f} | PR-AUC: {tm['pr_auc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
