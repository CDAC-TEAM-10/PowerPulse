"""Generate and execute notebooks against actual reports from run_final_evaluation."""
from pathlib import Path
import nbformat as nbf
import ast, contextlib, io, os

ROOT=Path(__file__).resolve().parents[1]
base="""from pathlib import Path
import os, sys
root = Path.cwd()
if not (root/'src').exists(): root = root.parent
os.chdir(root)
sys.path.insert(0, str(root))
import pandas as pd
out = root/'reports/metrics/final'
if not (out/'metadata.json').exists():
    from scripts.run_final_evaluation import main
    main()
"""
notebooks={
"04_trees_ensembles.ipynb":[
("md","# Step 4 — Decision tree, bagging and random forest\nIndependent fallback implementation for Team 10. Uses the shared preprocessing pipeline and common 80:20 holdout; five development folds tune all models for both targets. No test targets accessed."),
("code",base),
("code","names=['Decision Tree','Bagging','Random Forest']\ncomparison=pd.read_csv(out/'comparison.csv')\ncomparison[comparison.model.isin(names)].round(4)"),
("code","pd.read_csv(out/'tuning.csv').query('model in @names').round(4)"),
("code","pd.read_csv(out/'cv_metrics.csv').query('model in @names').round(4)"),
("code","pd.read_csv(out/'oob.csv').round(4)"),
("code","pd.read_csv(out/'feature_importance.csv').query('model == \"Random Forest\"').sort_values(['task','importance'],ascending=[True,False]).groupby('task').head(10).round(4)"),
("md","**Figures:** [Depth-tuned regression tree](../reports/figures/final/tree_regression.png), [classification tree](../reports/figures/final/tree_classification.png), [random forest importance](../reports/figures/final/feature_importance.png). Tree plots display the first three levels for readability; the full models use the selected depth. OOB score is R² for regression and accuracy for classification. Bagging importance averages its tree importances."),
("md","Reproduce with `python -m scripts.run_final_evaluation`. Models and preprocessing are implemented in [src/models/trees.py](../src/models/trees.py).")
],
"05_boosting.ipynb":[
("md","# Step 5 — AdaBoost and XGBoost\nRegression and classification models are tuned on five development folds. Each fold uses its own training-only early-stopping partition. XGBoost stops on validation RMSE or ROC-AUC; AdaBoost selects the best validation stage, with patience, then refits. Holdout and official test rows do not determine boosting rounds."),
("code",base),
("code","names=['AdaBoost','XGBoost']\npd.read_csv(out/'comparison.csv').query('model in @names').round(4)"),
("code","pd.read_csv(out/'tuning.csv').query('model in @names').round(4)"),
("code","pd.read_csv(out/'cv_metrics.csv').query('model in @names').round(4)"),
("code","pd.read_csv(out/'early_stopping.csv')"),
("md","[Training-only early-stopping curves](../reports/figures/final/boosting_early_stopping.png). Reproducible implementation: [src/models/boosting.py](../src/models/boosting.py).")
],
"07_model_evaluation.ipynb":[
("md","# Step 7 — Model evaluation and selection\nCommon 80:20 stratified holdout and five folds inside the development data. All preprocessing is fit locally. The comparison table reports holdout metrics; CV mean and sample SD are reported separately. Select each target model by development CV; the OOF F1 threshold is chosen before holdout evaluation."),
("code",base),
("code","pd.read_csv(out/'comparison.csv').round(4)"),
("code","t=pd.read_csv(out/'cv_metrics.csv');t['mean ± std']=t.apply(lambda r:f\"{r['mean']:.4f} ± {r['std']:.4f}\",axis=1);t.pivot(index=['model','task'],columns='metric',values='mean ± std').fillna('—')"),
("code","import json\nmeta=json.loads((out/'metadata.json').read_text());print(json.dumps(meta,indent=2))"),
("code","pd.read_csv(out/'confusion_matrix.csv',index_col=0)"),
("code","pd.read_csv(out/'group_audit.csv').round(4)"),
("md","[Holdout residual, ROC and confusion-matrix plots](../reports/figures/final/evaluation.png). Threshold maximizes development OOF F1; leaderboard files always contain continuous probabilities. Local validation is not the public/private leaderboard. The group audit is descriptive, not a fairness guarantee. See [final model card](../reports/model_card.md).")
]}
for name,cells in notebooks.items():
    nb=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(s) if k=='md' else nbf.v4.new_code_cell(s) for k,s in cells],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    # Execute Python cells directly: no Jupyter network kernel is required.
    os.chdir(ROOT)
    namespace={}
    count=0
    for cell in nb.cells:
        if cell.cell_type != 'code': continue
        count+=1
        cell.execution_count=count
        buf=io.StringIO()
        tree=ast.parse(cell.source)
        result=None
        with contextlib.redirect_stdout(buf):
            if tree.body and isinstance(tree.body[-1],ast.Expr):
                expr=tree.body.pop()
                exec(compile(tree,'<notebook>','exec'),namespace)
                result=eval(compile(ast.Expression(expr.value),'<notebook>','eval'),namespace)
            else:
                exec(compile(tree,'<notebook>','exec'),namespace)
        if buf.getvalue():
            cell.outputs.append(nbf.v4.new_output('stream',name='stdout',text=buf.getvalue()))
        if result is not None:
            data={'text/plain':str(result)}
            if hasattr(result,'to_html'):data['text/html']=result.to_html()
            cell.outputs.append(nbf.v4.new_output('execute_result',execution_count=count,data=data,metadata={}))
    nb.metadata['execution_note']='Code cells executed in-process against real generated reports.'
    nbf.write(nb,ROOT/'notebooks'/name)
    print('Executed',name)
