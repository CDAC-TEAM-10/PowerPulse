#!/usr/bin/env python3
"""Train PowerPulse ANN models and write reproducible candidate artefacts.

Example:
python scripts/train_ann.py \
  --train data/raw/powerpulse_train.csv \
  --test data/raw/powerpulse_test.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.ann import (
    ENERGY_TARGET,
    OVERLOAD_TARGET,
    ann_predictions,
    build_energy_ann,
    build_overload_ann,
    feature_frame,
    fit_ann_models,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt

RANDOM_STATE = 42


def select_warning_threshold(y_true: pd.Series, probability: np.ndarray) -> tuple[float, dict]:
    """Pick an F1-maximising candidate threshold using validation data only."""
    options = np.arange(0.05, 0.96, 0.01)
    threshold = max(options, key=lambda value: f1_score(y_true, probability >= value, zero_division=0))
    labels = probability >= threshold
    return float(threshold), {
        "warning_precision": float(precision_score(y_true, labels, zero_division=0)),
        "warning_recall": float(recall_score(y_true, labels, zero_division=0)),
        "warning_f1": float(f1_score(y_true, labels, zero_division=0)),
    }


def plot_learning_curves(energy_model, overload_model, output: Path) -> None:
    energy_mlp = energy_model.regressor_.named_steps["mlp"]
    overload_mlp = overload_model.named_steps["mlp"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, mlp, title, validation_label in [
        (axes[0], energy_mlp, "Energy ANN", "validation R²"),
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
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    X = feature_frame(train)
    X_train, X_valid, y_energy_train, y_energy_valid, y_peak_train, y_peak_valid = train_test_split(
        X,
        train[ENERGY_TARGET],
        train[OVERLOAD_TARGET],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=train[OVERLOAD_TARGET],
    )

    validation_energy_model = build_energy_ann().fit(X_train, y_energy_train)
    validation_overload_model = build_overload_ann().fit(X_train, y_peak_train)
    energy_prediction = np.clip(validation_energy_model.predict(X_valid), 0, None)
    overload_probability = validation_overload_model.predict_proba(X_valid)[:, 1]
    threshold, warning_metrics = select_warning_threshold(y_peak_valid, overload_probability)
    metrics = {
        "holdout_rmse": float(mean_squared_error(y_energy_valid, energy_prediction) ** 0.5),
        "holdout_mae": float(mean_absolute_error(y_energy_valid, energy_prediction)),
        "holdout_r2": float(r2_score(y_energy_valid, energy_prediction)),
        "holdout_accuracy_at_0_50": float(accuracy_score(y_peak_valid, overload_probability >= 0.5)),
        "holdout_f1_at_0_50": float(f1_score(y_peak_valid, overload_probability >= 0.5)),
        "holdout_roc_auc": float(roc_auc_score(y_peak_valid, overload_probability)),
        "warning_threshold": threshold,
        **warning_metrics,
    }

    energy_model, overload_model = fit_ann_models(train)
    for path in [args.artifacts_dir, args.submission.parent, args.metrics.parent, args.learning_curve.parent]:
        path.mkdir(parents=True, exist_ok=True)
    joblib.dump(energy_model, args.artifacts_dir / "ann_energy_regressor.joblib")
    joblib.dump(overload_model, args.artifacts_dir / "ann_overload_classifier.joblib")
    ann_predictions(test, energy_model, overload_model).to_csv(args.submission, index=False)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    plot_learning_curves(energy_model, overload_model, args.learning_curve)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
