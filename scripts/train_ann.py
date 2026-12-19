#!/usr/bin/env python3
"""Train, validate, and persist PowerPulse ANN models.

Example:
python3 scripts/train_ann.py \
  --train data/raw/powerpulse_train.csv \
  --test data/raw/powerpulse_test.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_validate, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.ann import (
    ENERGY_TARGET,
    OVERLOAD_TARGET,
    RAW_FEATURE_COLUMNS,
    ann_predictions,
    build_energy_ann,
    build_overload_ann,
    feature_frame,
    fit_ann_models,
    save_ann_models,
    warning_labels,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt

RANDOM_STATE = 42


def file_sha256(path: Path) -> str:
    """Return a content fingerprint so a run can be tied to its input files."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_warning_threshold(y_true: pd.Series, probability: np.ndarray) -> tuple[float, dict[str, float]]:
    """Choose an F1-maximising threshold from out-of-fold development predictions."""
    options = np.arange(0.05, 0.96, 0.01)
    threshold = max(options, key=lambda value: f1_score(y_true, probability >= value, zero_division=0))
    labels = warning_labels(probability, float(threshold))
    return float(threshold), {
        "precision": float(precision_score(y_true, labels, zero_division=0)),
        "recall": float(recall_score(y_true, labels, zero_division=0)),
        "f1": float(f1_score(y_true, labels, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, labels)),
    }


def probability_metrics(y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, float]:
    """Score probability quality and a documented operating threshold."""
    labels_050 = warning_labels(probability, 0.50)
    labels_threshold = warning_labels(probability, threshold)
    return {
        "positive_rate": float(np.mean(y_true)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "f1_at_0_50": float(f1_score(y_true, labels_050, zero_division=0)),
        "balanced_accuracy_at_0_50": float(balanced_accuracy_score(y_true, labels_050)),
        "precision_at_selected_threshold": float(precision_score(y_true, labels_threshold, zero_division=0)),
        "recall_at_selected_threshold": float(recall_score(y_true, labels_threshold, zero_division=0)),
        "f1_at_selected_threshold": float(f1_score(y_true, labels_threshold, zero_division=0)),
        "balanced_accuracy_at_selected_threshold": float(
            balanced_accuracy_score(y_true, labels_threshold)
        ),
    }


def development_cv_metrics(
    X: pd.DataFrame,
    y_energy: pd.Series,
    y_overload: pd.Series,
    folds: int,
) -> tuple[float, dict[str, object]]:
    """Create leakage-safe CV evidence and OOF probabilities for threshold selection."""
    regression_cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    classifier_cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    regression_scores = cross_validate(
        build_energy_ann(),
        X,
        y_energy,
        cv=regression_cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
    )
    oof_probability = cross_val_predict(
        build_overload_ann(), X, y_overload, cv=classifier_cv, method="predict_proba"
    )[:, 1]
    threshold, threshold_metrics = select_warning_threshold(y_overload, oof_probability)
    return threshold, {
        "folds": folds,
        "energy": {
            "rmse_mean": float(-np.mean(regression_scores["test_rmse"])),
            "rmse_std": float(np.std(-regression_scores["test_rmse"], ddof=1)),
            "mae_mean": float(-np.mean(regression_scores["test_mae"])),
            "mae_std": float(np.std(-regression_scores["test_mae"], ddof=1)),
            "r2_mean": float(np.mean(regression_scores["test_r2"])),
            "r2_std": float(np.std(regression_scores["test_r2"], ddof=1)),
        },
        "overload_oof": {
            **probability_metrics(y_overload, oof_probability, threshold),
            "selected_threshold_metrics": threshold_metrics,
        },
    }


def plot_learning_curves(energy_model, overload_model, output: Path) -> None:
    """Plot internal early-stopping scores; energy scores are on the log target scale."""
    energy_mlp = energy_model.regressor_.named_steps["mlp"]
    overload_mlp = overload_model.named_steps["mlp"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, mlp, title, validation_label in [
        (axes[0], energy_mlp, "Energy ANN", "validation R² (log target)"),
        (axes[1], overload_mlp, "Overload ANN", "validation accuracy"),
    ]:
        loss_line = axis.plot(mlp.loss_curve_, label="training loss", color="tab:blue")
        axis.set_ylabel("Training loss", color="tab:blue")
        score_axis = axis.twinx()
        score_lines = []
        if getattr(mlp, "validation_scores_", None) is not None:
            score_lines = score_axis.plot(
                mlp.validation_scores_, label=validation_label, color="tab:orange"
            )
        score_axis.set_ylabel(validation_label, color="tab:orange")
        axis.set(title=f"{title} learning curve", xlabel="Iteration")
        axis.legend(loss_line + score_lines, [line.get_label() for line in loss_line + score_lines])
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--submission", type=Path, default=Path("submissions/ann_candidate_submission.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/metrics/ann_metrics.json"))
    parser.add_argument("--learning-curve", type=Path, default=Path("reports/figures/ann_learning_curves.png"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/models/ann_metadata.json"))
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2.")

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    X = feature_frame(train)
    X_train, X_holdout, y_energy_train, y_energy_holdout, y_peak_train, y_peak_holdout = train_test_split(
        X,
        train[ENERGY_TARGET],
        train[OVERLOAD_TARGET],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=train[OVERLOAD_TARGET],
    )

    threshold, cv_metrics = development_cv_metrics(
        X_train, y_energy_train, y_peak_train, args.cv_folds
    )
    validation_energy_model = build_energy_ann().fit(X_train, y_energy_train)
    validation_overload_model = build_overload_ann().fit(X_train, y_peak_train)
    energy_prediction = np.clip(validation_energy_model.predict(X_holdout), 0, None)
    overload_probability = validation_overload_model.predict_proba(X_holdout)[:, 1]
    metrics = {
        "protocol": {
            "holdout_fraction": 0.20,
            "holdout_random_state": RANDOM_STATE,
            "overload_holdout_stratified": True,
            "threshold_selection": "F1-maximising OOF probabilities on development split only",
        },
        "selected_warning_threshold": threshold,
        "development_cv": cv_metrics,
        "holdout": {
            "energy_rmse": float(mean_squared_error(y_energy_holdout, energy_prediction) ** 0.5),
            "energy_mae": float(mean_absolute_error(y_energy_holdout, energy_prediction)),
            "energy_r2": float(r2_score(y_energy_holdout, energy_prediction)),
            "overload": probability_metrics(y_peak_holdout, overload_probability, threshold),
        },
    }

    energy_model, overload_model = fit_ann_models(train)
    for path in [args.submission.parent, args.metrics.parent, args.learning_curve.parent, args.metadata.parent]:
        path.mkdir(parents=True, exist_ok=True)
    energy_path, overload_path = save_ann_models(energy_model, overload_model, args.artifacts_dir)
    ann_predictions(test, energy_model, overload_model).to_csv(args.submission, index=False)
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_files": {"energy": str(energy_path), "overload": str(overload_path)},
        "targets": {"energy": ENERGY_TARGET, "overload": OVERLOAD_TARGET},
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "overload_output": "probability",
        "selected_warning_threshold": threshold,
        "input_sha256": {"train": file_sha256(args.train), "test": file_sha256(args.test)},
        "software": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
    }
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    args.metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    plot_learning_curves(energy_model, overload_model, args.learning_curve)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
