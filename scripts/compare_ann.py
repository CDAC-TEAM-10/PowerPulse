"""Compare the original ANN, shared-pipeline ANN and tree baselines.

Run from repository root: python -m scripts.compare_ann
Use only the labelled official train data for evaluation. Test data is read
for schema and ID validation and for predictions after comparison.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier, BaggingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.config import TRAIN_PATH, TEST_PATH, RANDOM_STATE, CV_FOLDS
from src.data_loader import validate_data, split_data, get_cv_splits, get_features_and_targets, get_test_features
from src.evaluation import evaluate_model, leaderboard_score
from src.models.ann import build_energy_ann, build_overload_ann, ann_predictions
from src.models.ann_shared import build_shared_energy_ann, build_shared_overload_ann
from src.preprocessing import build_pipeline


def models():
    """Fixed comparison baselines, not tuned leaderboard candidates."""
    seed = RANDOM_STATE
    dt_reg = DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=seed)
    dt_clf = DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=seed)
    return {
        "ANN original": (build_energy_ann(), build_overload_ann()),
        "ANN shared": (build_shared_energy_ann(), build_shared_overload_ann()),
        "Decision tree": (build_pipeline(dt_reg), build_pipeline(dt_clf)),
        "Bagging": (
            build_pipeline(BaggingRegressor(estimator=clone(dt_reg), n_estimators=100, max_samples=0.8, random_state=seed, n_jobs=1)),
            build_pipeline(BaggingClassifier(estimator=clone(dt_clf), n_estimators=100, max_samples=0.8, random_state=seed, n_jobs=1)),
        ),
        "Random forest": (
            build_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=1)),
            build_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=1)),
        ),
    }


def learning_curves(reg, clf, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, (mlp, title) in enumerate([
        (reg.regressor_.named_steps["model"], "Shared energy ANN"),
        (clf.named_steps["model"], "Shared overload ANN"),
    ]):
        axes[i, 0].plot(mlp.loss_curve_)
        axes[i, 0].set(title=title + " training loss", xlabel="Iteration", ylabel="Loss")
        axes[i, 1].plot(mlp.validation_scores_)
        axes[i, 1].set(title=title + " internal validation",
                       xlabel="Iteration", ylabel="Log-target R²" if i == 0 else "Accuracy")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--output", type=Path, default=Path("reports/metrics/ann_comparison"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/models/ann_shared"))
    args = parser.parse_args()
    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    validate_data(train, test)
    Xtr, Xva, yrtr, yrva, yctr, ycva = split_data(train)
    folds = get_cv_splits(Xtr, yctr)
    args.output.mkdir(parents=True, exist_ok=True)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    summary, cv_rows = [], []
    pairs = models()
    for name, (reg, clf) in pairs.items():
        print("Evaluating", name, flush=True)
        fitted_reg, reg_metrics, reg_cv = evaluate_model(reg, Xtr, Xva, yrtr, yrva, folds, "regression")
        fitted_clf, clf_metrics, clf_cv = evaluate_model(clf, Xtr, Xva, yctr, ycva, folds, "classification")
        score = leaderboard_score(reg_metrics["R2"], clf_metrics["ROC_AUC"])
        summary.append({"model": name, **reg_metrics, **clf_metrics, "local_score": score})
        for task, table in [("regression", reg_cv), ("classification", clf_cv)]:
            for metric, row in table.iterrows():
                cv_rows.append({"model": name, "task": task, "metric": metric,
                                "mean": row["mean"], "std": row["std"]})
        if name == "ANN shared":
            learning_curves(fitted_reg, fitted_clf, args.output / "learning_curves.png")
        print(summary[-1], flush=True)
    pd.DataFrame(summary).to_csv(args.output / "holdout_metrics.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(args.output / "cv_metrics.csv", index=False)
    metadata = {"train_rows": len(train), "test_rows": len(test),
                "development_rows": len(Xtr), "holdout_rows": len(Xva),
                "seed": RANDOM_STATE, "folds": CV_FOLDS,
                "train_sha256": sha(args.train), "test_sha256": sha(args.test),
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "classification_threshold": 0.5,
                "note": "Fixed baselines, shared stratified development folds; local score is not public leaderboard score."}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Independent candidate: preserve the original 72.8 leaderboard CSV.
    X, yr, yc = get_features_and_targets(train)
    reg, clf = pairs["ANN shared"]
    reg.fit(X, yr)
    clf.fit(X, yc)
    pred = ann_predictions(test, reg, clf)
    _, ids = get_test_features(test)
    assert pred["id"].equals(ids.reset_index(drop=True))
    assert np.isfinite(pred[["energy_mwh", "peak_overload"]]).all().all()
    assert pred["energy_mwh"].ge(0).all()
    assert pred["peak_overload"].between(0, 1).all()
    pred.to_csv(args.output / "ann_shared_candidate.csv", index=False)
    joblib.dump(reg, args.artifacts / "energy.joblib")
    joblib.dump(clf, args.artifacts / "overload.joblib")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
