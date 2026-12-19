# PowerPulse model card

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
