# Final implementation and evidence (fallback integration branch)

This independent fallback was prepared for team-lead review; it does not overwrite teammates' feature branches or claim authorship on their behalf. Existing ANN/regression code and original leaderboard CSVs are retained.

| Milestone | Evidence |
| --- | --- |
| 4: depth-tuned Decision Tree, Bagging and Random Forest, both targets | [Executed notebook](../notebooks/04_trees_ensembles.ipynb), [source](../src/models/trees.py), [OOB](../reports/metrics/final/oob.csv), [importance](../reports/metrics/final/feature_importance.csv), [tree plots (regression)](../reports/figures/final/tree_regression.png), [classification](../reports/figures/final/tree_classification.png) |
| 5: AdaBoost and XGBoost for both targets | [Executed notebook](../notebooks/05_boosting.ipynb), [source](../src/models/boosting.py), [CV tuning](../reports/metrics/final/tuning.csv), [early stopping](../reports/metrics/final/early_stopping.csv), [curves](../reports/figures/final/boosting_early_stopping.png) |
| 7: final evaluation and selection | [Executed notebook](../notebooks/07_model_evaluation.ipynb), [comparison](../reports/metrics/final/comparison.csv), [CV mean ± sample SD](../reports/metrics/final/cv_metrics.csv), [evaluation plots](../reports/figures/final/evaluation.png), [threshold and selection](../reports/metrics/final/metadata.json) |
| Final model card and inference application | [Model card](../reports/model_card.md), [Streamlit app](../app/streamlit_app.py), [inference](../src/final_predict.py), [smoke test](../reports/metrics/final/app_smoke_test.txt), [unit tests](../tests/test_final_predict.py) |

## Reproduce
Place the official CSVs under data/raw/; do not commit raw data. From project root:
```bash
python -m pip install -r requirements.txt
python -m scripts.run_final_evaluation
python -m unittest discover -s tests
python -m streamlit run app/streamlit_app.py
```
The run uses 3,200 development and 800 holdout rows and the same five stratified development folds for energy and overload. Each candidate learns all preprocessing solely within the relevant training partition. Early stopping for boosting uses a split within each training fold, then refits at the selected round count. AdaBoost staged predictions select the stopping stage; XGBoost uses its validation evaluation set. Some XGBoost fits can reach the round cap before patience triggers. All reports are actual measured results. Notebook code cells were executed in-process on these reports; no fabricated outputs. The local Jupyter kernel was unavailable due to the environment's network restrictions. Tree plots show up to three levels for readability, not the full tree.

The chosen independent target pair (log-target polynomial Ridge alpha 1 and logistic C 0.1) scores 75.045 local development CV and 74.199 on fixed holdout. Warnings use an OOF-F1 threshold of 0.31773, not a leaderboard binary label. This candidate isn't a claimed public result; preserve the previous official 76.6 submission. App's default-form prediction produced 1.265 MWh and 35.5% overload probability in a real Streamlit AppTest, using reloaded saved pipelines. Model binaries are regenerated locally (gitignore policy).
