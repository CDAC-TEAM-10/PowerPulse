# PowerPulse model card

## ANN candidate

The ANN component contains two independent feed-forward models: an
`MLPRegressor` with a `log1p` target transform for `energy_mwh`, and an
`MLPClassifier` returning `peak_overload` probability. IDs are excluded.

Median/mode imputation, one-hot encoding, standardisation and engineered
features are all inside sklearn pipelines, so cross-validation does not leak
preprocessing fitted on validation folds.

### Initial validation evidence

The 4,000-row training run used a stratified 80/20 holdout plus five-fold CV.

| Target | Holdout | 5-fold CV |
|---|---:|---:|
| Energy RMSE | 0.5324 | 0.4103 ± 0.0698 |
| Energy MAE | 0.2578 | 0.2226 ± 0.0242 |
| Energy R² | 0.9716 | 0.9754 ± 0.0028 |
| Overload ROC-AUC | 0.7427 | 0.7326 ± 0.0251 |
| Overload F1 | 0.5167 at 0.50 | 0.4933 ± 0.0419 at 0.50 |

For earlier warnings, a validation-only candidate threshold of **0.28** reached
recall 0.7287 and F1 0.5884. Choose the final threshold from the business cost
of missed overloads versus unnecessary warnings, never test-set labels.

## Reproduce

```bash
python scripts/train_ann.py \
  --train data/raw/powerpulse_train.csv \
  --test data/raw/powerpulse_test.csv
```

The command writes ignored fitted model binaries, a candidate submission CSV,
validation metrics and learning-curve figure.
