# PowerPulse — Team 10

CDAC ML Case Study Hackathon: predict building daily energy consumption (MWh) and peak overload probability.

## Problem and dataset

The official dataset has 4,000 training rows and 1,500 test rows. There are 15 input features describing building characteristics, occupancy, weather and equipment. Targets are `energy_mwh` (regression) and `peak_overload` (binary classification). Exclude IDs and both targets from model features. Submission: `id,energy_mwh,peak_overload`, with probabilities in [0,1]. Raw data are not committed; use the official Saarthi360 files.

Official scoring combines R² and Gini (2 × ROC-AUC − 1), weighted equally. Public baseline: 60.3; target: 67.9. Verified public leaderboard best: 77.1 (previous candidates 72.8 and 76.6). Local CV scores are not public leaderboard scores.

## Milestones and review evidence

| Step | Status | Evidence |
| --- | --- | --- |
| 1. EDA and data quality | Implemented; portal AI checked | [EDA notebook](notebooks/01_eda.ipynb), [data inspection](src/inspect_data.py) |
| 2. Features and leak-free pipeline | Implemented; portal AI checked | [feature engineering](src/features.py), [preprocessing](src/preprocessing.py), [data loader](src/data_loader.py), [config](src/config.py), [model contract](docs/MODEL_CONTRACT.md) |
| 3. Regression family | Implemented; portal AI checked | [Executed regression notebook](notebooks/03_regression.ipynb) |
| 4. Decision trees, bagging, random forest | Implemented and tested; portal proof pending | [Executed notebook](notebooks/04_trees_ensembles.ipynb), [models](src/models/trees.py), [OOB](reports/metrics/final/oob.csv), [importance](reports/metrics/final/feature_importance.csv), [tree plot](reports/figures/final/tree_regression.png) |
| 5. AdaBoost and XGBoost | Implemented and tested; portal proof pending | [Executed notebook](notebooks/05_boosting.ipynb), [models](src/models/boosting.py), [CV tuning](reports/metrics/final/tuning.csv), [early stopping](reports/metrics/final/early_stopping.csv) |
| 6. Neural networks (ANN) | Implemented; portal AI checked | [ANN comparison report](docs/ANN_COMPARISON.md), [ANN implementation](src/models/ann.py), [shared ANN](src/models/ann_shared.py), [training script](scripts/train_ann.py), [learning curves](reports/figures/ann_learning_curves.png), [CV metrics](reports/metrics/ann_comparison/cv_metrics.csv), [holdout metrics](reports/metrics/ann_comparison/holdout_metrics.csv) |
| 7. Model evaluation and selection | Implemented and tested; portal proof pending | [Executed notebook](notebooks/07_model_evaluation.ipynb), [comparison](reports/metrics/final/comparison.csv), [CV mean/std](reports/metrics/final/cv_metrics.csv), [evaluation plots](reports/figures/final/evaluation.png) |
| Final model card and prediction app | Implemented and tested; portal proof pending | [model card](reports/model_card.md), [Streamlit app](app/streamlit_app.py), [inference](src/final_predict.py), [app smoke test](reports/metrics/final/app_smoke_test.txt) |

### Step 3: Regression family

The executed notebook compares Linear, Polynomial, Ridge, Lasso and Elastic Net regression on raw and log targets; it includes fold-local imputation/feature engineering, nested five-fold model selection and evaluation, coefficients, residuals and logistic regression for overload probabilities. Selected model: log-target polynomial Ridge (alpha=1) and logistic regression (C=0.03). Recorded local nested-CV estimated score is 74.89695; the generated regression candidate reached a team-reported public score of 76.6. Run the notebook with the official CSVs (e.g. under `data/raw`) to generate `submission_step3.csv`. The notebook verifies all 1,500 test IDs and prediction ranges.

### Step 6: ANN and comparative evaluation

The original sklearn MLP predicts both targets with scaled inputs, early stopping and learning curves. A second ANN variant reuses the shared preprocessing pipeline. [ANN comparison report](docs/ANN_COMPARISON.md) documents the paired 80:20 validation and five-fold development comparison against decision tree, bagging and random forest baselines; those baselines are not the final tuned Step 4 submission. The original candidate is preserved at [ann_candidate_submission.csv](submissions/ann_candidate_submission.csv); the [shared candidate](reports/metrics/ann_comparison/ann_shared_candidate.csv) is separate.

### Steps 4, 5, 7 and final app

The [final evidence index](docs/FINAL_VALIDATION.md) links all executed notebooks, measured reports and plots. Decision Tree, Bagging, Random Forest, AdaBoost and XGBoost were trained and tuned for both targets on five development folds. OOB and feature importance are recorded; early-stopping selection uses training-only validation splits. The final comparison covers RMSE, MAE, R², accuracy, precision, recall, F1 and ROC-AUC, with mean and standard deviation, threshold selection on development OOF predictions, confusion matrix, ROC and residuals. Step 7 selected log-target polynomial Ridge and Logistic Regression based on development CV (75.045 local; 74.199 holdout); these are not official leaderboard scores. The Streamlit app was tested end to end using regenerated saved models and returns both MWh and overload probability.

## Reproduce

1. Use Python 3.11 or compatible environment; install `requirements.txt`.
2. Download official `train.csv`, `test.csv` and `sample_submission.csv` to `data/raw/`.
3. Run `python -m src.inspect_data` from the repository root and open the milestone notebooks.
4. Run `python -m scripts.compare_ann` for the ANN comparison and `python -m unittest discover -s tests` for tests. Run the regression notebook end to end for its candidate CSV.
5. Run `python -m scripts.run_final_evaluation` to reproduce the full comparison, plots and locally saved selected models. Run `python -m streamlit run app/streamlit_app.py` to use the prediction app. Model binary files are intentionally ignored and regenerated by training.

## Team workflow

Feature branches target `develop` for integration. Reviewed and verified changes are promoted to `main` for submission.

| Member | Ownership |
| --- | --- |
| Tanmay Navhade (lead) | Shared pipeline, evaluation, integration and submissions |
| Neha Gupta | EDA |
| Rugved Zade | Regression family |
| Sourabh Patil | Trees, ensembles and boosting |
| Suyash Garje | ANN |
| Tanashree Done | Prediction pipeline and app |

See [development guide](docs/DEVELOPMENT_GUIDE.md) for collaboration and [model contract](docs/MODEL_CONTRACT.md) for shared conventions.
