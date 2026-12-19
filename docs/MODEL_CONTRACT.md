# PowerPulse — Shared Model Development Contract

## 1. Objective

Develop regression and classification models using
a common, reusable, leak-free ML pipeline.

## 2. Dataset

Use only the official PowerPulse datasets.

- Training records: 4000
- Testing records: 1500
- Original input features: 15
- Engineered input features: 7
- Expected transformed features: 39

Targets:

- energy_mwh: Regression
- peak_overload: Binary classification

Do not include record IDs or either target in model inputs.

## 3. Shared Modules

| Module | Responsibility |
|---|---|
| src/config.py | Shared configuration |
| src/data_loader.py | Dataset loading and validation |
| src/features.py | Reusable feature engineering |
| src/preprocessing.py | Reusable preprocessing |
| src/evaluation.py | Common model evaluation |

Do not independently reimplement these modules.
Propose changes through a pull request if required.

## 4. Validation Strategy

- Random state: 42
- Training records: 3200
- Holdout validation records: 800
- Cross-validation: 5 folds
- Stratification: peak_overload

Use the shared get_cv_splits() function for both
regression and classification.

Use cross-validation for model and hyperparameter
selection. Reserve holdout validation for confirmation.

Do not use official test data for model fitting or tuning.

## 5. Shared Pipeline Usage

Run notebooks and scripts from the project root,
or configure the project root on the Python import path.

```python
from src.data_loader import (
    load_data,
    split_data,
    get_cv_splits
)

from src.preprocessing import build_pipeline
from src.evaluation import evaluate_model

train, test = load_data()

(
    X_train,
    X_val,
    y_reg_train,
    y_reg_val,
    y_clf_train,
    y_clf_val
) = split_data(train)

folds = get_cv_splits(X_train, y_clf_train)
```

## 6. Regression Model Example

```python
from sklearn.ensemble import RandomForestRegressor

pipeline = build_pipeline(
    model=RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),
    scale_numeric=False
)

model, metrics, cv_summary = evaluate_model(
    pipeline,
    X_train,
    X_val,
    y_reg_train,
    y_reg_val,
    folds,
    task="regression"
)

print(metrics)
print(cv_summary)
```

## 7. Classification Model Example

```python
from sklearn.ensemble import RandomForestClassifier

pipeline = build_pipeline(
    model=RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    scale_numeric=False
)

model, metrics, cv_summary = evaluate_model(
    pipeline,
    X_train,
    X_val,
    y_clf_train,
    y_clf_val,
    folds,
    task="classification"
)

print(metrics)
print(cv_summary)
```

## 8. Scaling Configuration

Enable scaling for:

- Ridge
- Lasso
- Elastic Net
- Logistic Regression
- ANN

Scaling is optional for ordinary linear regression.

Generally disable scaling for:

- Decision Tree
- Random Forest
- Tree-based Bagging
- Tree-based AdaBoost
- XGBoost

Use scale_numeric=True or scale_numeric=False
when calling build_pipeline().

## 9. Model Evaluation Requirements

Regression:

- RMSE
- MAE
- R2

Classification:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC

Report five-fold cross-validation mean and standard
deviation for every required metric.

For hyperparameter tuning, pass the complete unfitted
pipeline into GridSearchCV or RandomizedSearchCV
with the shared CV folds.

Do not preprocess the entire dataset before CV.

## 10. Workstream Ownership

Rugved:
- Linear and polynomial regression
- Ridge, Lasso, Elastic Net
- Raw vs log target comparison
- Logistic regression
- Coefficient interpretation

Sourabh:
- Decision Tree
- Bagging
- Random Forest
- AdaBoost
- XGBoost
- Regression and classification variants
- Hyperparameter tuning
- Feature importance
- OOB scoring where supported
- XGBoost early stopping using training-only splits

Suyash:
- ANN Regression
- ANN Classification
- Early stopping
- Learning curves
- Hyperparameter tuning

For Keras or PyTorch, reuse build_preprocessor()
and fit a fresh instance within each training fold.

Neha:
- Detailed EDA
- Data quality analysis
- Business insights

Tanashree:
- Pipeline verification and tests
- Prediction application
- Model card

Tanmay:
- Shared ML foundation
- Integrated evaluation
- Leaderboard and production releases

## 11. Mandatory Deliverables

Every model developer must provide:

1. Executable model notebook
2. Reusable Python implementation
3. Model hyperparameters
4. Local validation metrics
5. Cross-validation metrics
6. Required evaluation plots
7. Saved fitted pipeline or model and preprocessor
8. Git commits and pull request
9. Known limitations

## 12. Leaderboard Submission

Expected file format:

id,energy_mwh,peak_overload

The file must contain exactly 1500 test IDs.

peak_overload must be a probability between 0 and 1,
not a predicted binary class.

All official submissions are coordinated by Tanmay.

## 13. Git Workflow

- Work on the assigned feature branch.
- Synchronize with develop before starting.
- Commit only relevant files.
- Create pull requests into develop.
- Do not push directly to main.
- Production releases are managed by Tanmay.

## 14. Important Rules

- Preserve the original raw datasets.
- Never manually label the official test dataset.
- Never use target-derived predictors.
- Fit preprocessing on training folds only.
- Use reproducible settings.
- Record actual results; never fabricate metrics.