import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ==========================================
# Regression Metrics
# ==========================================

def regression_metrics(y_true, y_pred):

    return {
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "R2": float(
            r2_score(y_true, y_pred)
        )
    }


# ==========================================
# Classification Metrics
# ==========================================

def classification_metrics(
    y_true,
    y_proba,
    threshold=0.5
):

    y_proba = np.asarray(y_proba)

    y_pred = (y_proba >= threshold).astype(int)

    return {
        "Accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "ROC_AUC": float(
            roc_auc_score(y_true, y_proba)
        )
    }


# ==========================================
# PowerPulse Combined Score
# ==========================================

def leaderboard_score(r2, auc):

    gini = (2 * auc) - 1

    score = (
        50 * max(0, r2)
        + 50 * max(0, gini)
    )

    return float(score)


# ==========================================
# Cross-Validation
# ==========================================

def evaluate_cv(pipeline, X, y, cv_splits, task):

    if task == "regression":

        scoring = {
            "RMSE": "neg_root_mean_squared_error",
            "MAE": "neg_mean_absolute_error",
            "R2": "r2"
        }

    elif task == "classification":

        scoring = {
            "Accuracy": "accuracy",
            "Precision": "precision",
            "Recall": "recall",
            "F1": "f1",
            "ROC_AUC": "roc_auc"
        }

    else:
        raise ValueError(
            "Task must be regression or classification"
        )

    cv_results = cross_validate(
        estimator=pipeline,
        X=X,
        y=y,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    summary = {}

    for metric in scoring:

        scores = cv_results[f"test_{metric}"]

        # Convert negative sklearn error scores
        # back to positive error values
        if metric in ["RMSE", "MAE"]:
            scores = -scores

        summary[metric] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores))
        }

    return pd.DataFrame(summary).T


# ==========================================
# Model Evaluation
# ==========================================

def evaluate_model(
    pipeline,
    X_train,
    X_val,
    y_train,
    y_val,
    cv_splits,
    task
):

    # Cross-validation using the complete pipeline
    cv_summary = evaluate_cv(
        pipeline,
        X_train,
        y_train,
        cv_splits,
        task
    )

    # Fit a fresh complete pipeline on training data
    fitted_pipeline = clone(pipeline)

    fitted_pipeline.fit(X_train, y_train)

    if task == "regression":

        y_pred = fitted_pipeline.predict(X_val)

        metrics = regression_metrics(
            y_val,
            y_pred
        )

    elif task == "classification":

        class_index = list(
            fitted_pipeline.classes_
        ).index(1)

        y_proba = fitted_pipeline.predict_proba(
            X_val
        )[:, class_index]

        metrics = classification_metrics(
            y_val,
            y_proba
        )

    else:
        raise ValueError("Invalid task")

    return fitted_pipeline, metrics, cv_summary


# ==========================================
# Module Verification
# ==========================================

if __name__ == "__main__":

    from sklearn.linear_model import (
        LinearRegression,
        LogisticRegression
    )

    from src.config import (
        RANDOM_STATE,
        BASELINE_SCORE,
        TARGET_SCORE
    )

    from src.data_loader import (
        load_data,
        split_data,
        get_cv_splits
    )

    from src.preprocessing import build_pipeline


    # Load official dataset
    train, test = load_data()

    (
        X_train,
        X_val,
        y_reg_train,
        y_reg_val,
        y_clf_train,
        y_clf_val
    ) = split_data(train)

    # Generate identical CV folds for both tasks
    folds = get_cv_splits(
        X_train,
        y_clf_train
    )


    # ======================================
    # Linear Regression Verification
    # ======================================

    reg_pipeline = build_pipeline(
        model=LinearRegression(),
        scale_numeric=True
    )

    reg_model, reg_metrics, reg_cv = evaluate_model(
        reg_pipeline,
        X_train,
        X_val,
        y_reg_train,
        y_reg_val,
        folds,
        task="regression"
    )

    print("\n--- REGRESSION METRICS ---")
    print(pd.Series(reg_metrics).round(4))

    print("\n--- REGRESSION CROSS-VALIDATION ---")
    print(reg_cv.round(4))


    # ======================================
    # Logistic Regression Verification
    # ======================================

    clf_pipeline = build_pipeline(
        model=LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),
        scale_numeric=True
    )

    clf_model, clf_metrics, clf_cv = evaluate_model(
        clf_pipeline,
        X_train,
        X_val,
        y_clf_train,
        y_clf_val,
        folds,
        task="classification"
    )

    print("\n--- CLASSIFICATION METRICS ---")
    print(pd.Series(clf_metrics).round(4))

    print("\n--- CLASSIFICATION CROSS-VALIDATION ---")
    print(clf_cv.round(4))


    # ======================================
    # Estimated Combined Score
    # ======================================

    score = leaderboard_score(
        reg_metrics["R2"],
        clf_metrics["ROC_AUC"]
    )

    print("\n--- LOCAL VALIDATION SCORE ---")

    print(f"Estimated score: {score:.2f}")

    print(f"Official baseline: {BASELINE_SCORE}")

    print(f"Official target: {TARGET_SCORE}")

    print(
        "\nEvaluation framework verification successful."
    )