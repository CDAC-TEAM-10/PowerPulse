# Final integrated model card — PowerPulse

## Intended use
Forecast daily building electricity consumption in MWh and probability of peak overload. Inputs are the 15 official building, occupancy, weather, equipment and calendar features. The app is a demonstration, not a building control or safety system. IDs and both labels are excluded from predictors.

## Data and validation
4,000 labelled official records, 1,500 hidden-target test records. 80:20 stratified development/holdout split; five-fold development tuning with fold-local imputers, encoding and engineering. Model family selection uses development CV R² for energy and ROC-AUC for overload. Test labels were not available or used. The grid-selection CV estimates are not independent of hyperparameter selection; confirm using the fixed holdout. Public leaderboard score and local results are distinct.

## Selected deployable model pair
- Log-target polynomial Ridge (alpha=1.0), selected CV R² 0.98954; holdout R² 0.98056, RMSE 0.44061 MWh, MAE 0.13454 MWh.
- Logistic regression (C=0.1), selected development CV ROC-AUC 0.75568; holdout ROC-AUC 0.75172.
- Mean development paired score 75.04498; holdout score 74.19938. The earlier C=0.03 regression candidate's team-reported public score is 76.6. This selected pair is a different local candidate and has not been scored on the official leaderboard.
- Operational warning threshold 0.31773, chosen to maximize F1 on development out-of-fold probabilities. Holdout F1 at this threshold 0.58293; recall 0.70155, precision 0.49862. All leaderboard predictions preserve continuous probabilities.

## Limits and fairness
Small synthetic/case-study dataset, missing temperatures, temporal and demographic shift, unusual building sizes outside the training distribution and class imbalance (32.3% overload). The selected models may underperform on unseen cities or building types; do not assume calibrated probabilities. Review the descriptive [group audit](metrics/final/group_audit.csv) of holdout recall and false-positive rates by city and building type; no protected-person attribute is provided and this is not a fairness guarantee. Human review is required before operational use.

## Reproduction and deployment
Place official CSVs in data/raw/. Install requirements.txt and run:
```bash
python -m scripts.run_final_evaluation
python -m streamlit run app/streamlit_app.py
```
Training writes both fitted pipelines and metadata in artifacts/models/. Model binary files remain ignored as per repository policy and are regenerated locally. App loads those saved models, validates input columns and emits MWh, probability and warning. The training command checks 1,500 IDs, ranges and model serialization. See [app smoke test](metrics/final/app_smoke_test.txt), [comparison](metrics/final/comparison.csv), [CV mean and std](metrics/final/cv_metrics.csv), [tuning](metrics/final/tuning.csv), [metadata](metrics/final/metadata.json), [evaluation plots](figures/final/evaluation.png). The reproducible candidate is `submissions/final_comparison_candidate.csv`; it does not replace existing leaderboard submissions.

---

## Historical ANN model card (preserved)


## ANN candidate

The ANN component contains two independent feed-forward models: an
`MLPRegressor` with a `log1p` target transform for `energy_mwh`, and an
`MLPClassifier` returning a `peak_overload` probability. IDs and targets are
excluded. Median/mode imputation, one-hot encoding, standardisation, and
engineered features are inside sklearn pipelines, so each fitted fold learns
preprocessing only from its training rows.

## Validation protocol

`scripts/train_ann.py` makes a stratified 80/20 holdout split for
`peak_overload`. It uses only the 80% development partition for shuffled,
five-fold cross-validation and out-of-fold overload probabilities. The warning
threshold is selected from those out-of-fold probabilities; the untouched 20%
holdout is used once for final reported metrics.

The run writes both CV and holdout results to `reports/metrics/ann_metrics.json`.
Do not quote a metric unless that JSON was created from the dataset and commit
being discussed. The committed raw CSV files are intentionally ignored, so
results cannot be independently reproduced without the source data.

`peak_overload` is emitted as a probability by default. The selected warning
threshold is saved in `artifacts/models/ann_metadata.json`; consumers requiring
hard warning labels must apply that stored threshold explicitly. Confirm the
competition's submission contract before changing probabilities to labels.

## Reproduce

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 scripts/train_ann.py \
  --train data/raw/powerpulse_train.csv \
  --test data/raw/powerpulse_test.csv
```

The command writes ignored fitted pipelines, their metadata (including input
hashes and the selected threshold), a candidate submission CSV, validation
metrics, and learning curves.

