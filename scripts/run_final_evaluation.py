"""Train/tune using the shared 80:20 split; save measured results and deployable pipelines."""
import json, hashlib, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
import xgboost
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from sklearn.tree import plot_tree
from threadpoolctl import threadpool_limits
from src.config import ROOT_DIR,TRAIN_PATH,TEST_PATH,SAMPLE_SUBMISSION_PATH
from src.data_loader import load_data,split_data,get_cv_splits,get_features_and_targets,get_test_features
from src.evaluation import regression_metrics,classification_metrics
from src.models.trees import tree_candidates
from src.models.boosting import boosting_candidates
from src.models.regression_reference import preprocessing,assemble,regression,logistic
from src.models.ann import build_energy_ann,build_overload_ann
from src.models.ann_shared import build_shared_energy_ann,build_shared_overload_ann

OUTPUT=ROOT_DIR/'reports/metrics/final'
FIG=ROOT_DIR/'reports/figures/final'
ART=ROOT_DIR/'artifacts/models'
def reg_family():
    d={}
    for n in ['Linear','Polynomial','Ridge','Lasso','Elastic Net']:
        params={'Linear':{},'Polynomial':{'alpha':1.},'Ridge':{'alpha':1.},'Lasso':{'alpha':.001},'Elastic Net':{'alpha':.001,'l1_ratio':.5}}[n]
        d[n]=[({'target':scale,**params},assemble(preprocessing('poly' if n=='Polynomial' else 'base'),regression(n,scale,params))) for scale in ['Raw','Log']]
    return d
def metric(y,p,task):return regression_metrics(y,np.maximum(p,0)) if task=='regression' else classification_metrics(y,p,.5)
def predict(m,X,task):return np.maximum(m.predict(X),0) if task=='regression' else m.predict_proba(X)[:,1]
def score(r2,auc):return 50*r2+50*(2*auc-1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def select_family(name,models,task,Xtr,ytr,folds,summary,tuning,selected):
    key='R2' if task=='regression' else 'ROC_AUC'
    best=None
    for params,prototype in models:
        records=[];oof=np.empty(len(ytr));rounds=[]
        for i,j in folds:
            m=clone(prototype).fit(Xtr.iloc[i],ytr.iloc[i])
            p=predict(m,Xtr.iloc[j],task);oof[j]=p;records.append(metric(ytr.iloc[j],p,task))
            if hasattr(m,'best_rounds_'):rounds.append(m.best_rounds_)
        df=pd.DataFrame(records);avg=df.mean().to_dict();std=df.std(ddof=1).to_dict()
        tuning.append({'model':name,'task':task,'params':json.dumps(params),'mean_selection_metric':avg[key],
                       'selection_metric':key,'std':std[key],'fold_early_stop_rounds':json.dumps(rounds)})
        if best is None or avg[key]>best[0]:best=(avg[key],params,prototype,avg,std,oof)
    _,params,proto,avg,std,oof=best
    summary.extend({'model':name,'task':task,'metric':k,'mean':avg[k],'std':std[k]} for k in avg)
    selected[name]=dict(params=params,prototype=proto,cv=avg,oof=oof)
    print(task,name,params,key,round(avg[key],4),flush=True)
def feature_summary(model):
    from src.features import ENGINEERED_FEATURES
    from src.config import NUMERICAL_FEATURES,CATEGORICAL_FEATURES
    pre=model.named_steps['preprocessor'];enc=pre.named_steps['column_transformer'];names=enc.get_feature_names_out()
    fitted=model.named_steps['model']
    if hasattr(fitted,'feature_importances_'):imp=fitted.feature_importances_
    elif hasattr(fitted,'estimators_'):
        imp=np.zeros(len(names))
        for t,features in zip(fitted.estimators_,fitted.estimators_features_):imp[features]+=t.feature_importances_
        imp/=len(fitted.estimators_)
    else:raise ValueError("No importance")
    return fitted,names,imp
def group_audit(X,y,proba,threshold):
    out=[]
    for group in ['city','building_type']:
        for value in sorted(X[group].unique()):
            mask=np.asarray(X[group]==value);truth=np.asarray(y)[mask];pred=(proba[mask]>=threshold).astype(int)
            tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[0,1]).ravel()
            out.append(dict(group=group,value=value,n=int(mask.sum()),false_positive_rate=fp/(fp+tn) if fp+tn else None,
                            recall=tp/(tp+fn) if tp+fn else None))
    return out

def main():
    for p in [OUTPUT,FIG,ART]:p.mkdir(parents=True,exist_ok=True)
    train,test=load_data()
    Xtr,Xva,yrtr,yrva,yctr,ycva=split_data(train)
    folds=get_cv_splits(Xtr,yctr)
    regs={**reg_family(),**tree_candidates(),**boosting_candidates(),
          'ANN original':[({},build_energy_ann())],'ANN shared':[({},build_shared_energy_ann())]}
    clfs={'Logistic Regression':[({'C':c},assemble(preprocessing('risk'),logistic(c))) for c in [.03,.1]],
          **tree_candidates(True),**boosting_candidates(True),
          'ANN original':[({},build_overload_ann())],'ANN shared':[({},build_shared_overload_ann())]}
    summary=[];tuning=[];selr={};selc={}
    with threadpool_limits(limits=1):
        for n,m in regs.items():select_family(n,m,'regression',Xtr,yrtr,folds,summary,tuning,selr)
        for n,m in clfs.items():select_family(n,m,'classification',Xtr,yctr,folds,summary,tuning,selc)
        # Model and threshold selection solely from development CV/OOF.
        nr=max(selr,key=lambda k:selr[k]['cv']['R2']);nc=max(selc,key=lambda k:selc[k]['cv']['ROC_AUC'])
        precision,recall,thresholds=precision_recall_curve(yctr,selc[nc]['oof'])
        f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12);threshold=float(thresholds[np.argmax(f1)])
        holdr={};holdc={};fitr={};fitc={}
        for n,s in selr.items():
            m=clone(s['prototype']).fit(Xtr,yrtr);fitr[n]=m;holdr[n]=metric(yrva,predict(m,Xva,'regression'),'regression')
        for n,s in selc.items():
            m=clone(s['prototype']).fit(Xtr,yctr);fitc[n]=m;holdc[n]=metric(ycva,predict(m,Xva,'classification'),'classification')
        rows=[]
        for n in selr:
            c=n if n in selc else 'Logistic Regression'
            rows.append({'model':n,'classification_model':c,**holdr[n],**holdc[c],
                         'local_score':score(holdr[n]['R2'],holdc[c]['ROC_AUC']),
                         'cv_score':score(selr[n]['cv']['R2'],selc[c]['cv']['ROC_AUC'])})
        rows.append({'model':'Selected pair','regression_model':nr,'classification_model':nc,**holdr[nr],**holdc[nc],
                     'local_score':score(holdr[nr]['R2'],holdc[nc]['ROC_AUC']),
                     'cv_score':score(selr[nr]['cv']['R2'],selc[nc]['cv']['ROC_AUC'])})
        pd.DataFrame(rows).to_csv(OUTPUT/'comparison.csv',index=False)
        pd.DataFrame(summary).to_csv(OUTPUT/'cv_metrics.csv',index=False)
        pd.DataFrame(tuning).to_csv(OUTPUT/'tuning.csv',index=False)
        oob=[];importance=[]
        for task,models in [('regression',fitr),('classification',fitc)]:
            for name in ['Decision Tree','Bagging','Random Forest']:
                m,names,imp=feature_summary(models[name])
                if hasattr(m,'oob_score_'):oob.append({'model':name,'task':task,'oob_score':m.oob_score_,'definition':'R2' if task=='regression' else 'accuracy'})
                importance.extend({'model':name,'task':task,'feature':f,'importance':v} for f,v in zip(names,imp))
                if name=='Decision Tree':
                    fig,ax=plt.subplots(figsize=(14,7));plot_tree(m,feature_names=names,filled=True,max_depth=3,fontsize=7,ax=ax);fig.tight_layout();fig.savefig(FIG/f'tree_{task}.png',dpi=120);plt.close(fig)
        pd.DataFrame(oob).to_csv(OUTPUT/'oob.csv',index=False)
        pd.DataFrame(importance).to_csv(OUTPUT/'feature_importance.csv',index=False)
        impdf=pd.DataFrame(importance)
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for task,ax in zip(['regression','classification'],axes):
            x=impdf[(impdf.model=='Random Forest')&(impdf.task==task)].nlargest(10,'importance').sort_values('importance');ax.barh(x.feature,x.importance);ax.set_title(task)
        fig.tight_layout();fig.savefig(FIG/'feature_importance.png',dpi=120);plt.close(fig)
        rounds=[]
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for a,(task,models) in enumerate([('regression',fitr),('classification',fitc)]):
            for b,name in enumerate(['AdaBoost','XGBoost']):
                m=models[name];rounds.append({'model':name,'task':task,'best_rounds':m.best_rounds_,'validation_rounds':len(m.stop_history_)})
                axes[a,b].plot(range(1,len(m.stop_history_)+1),m.stop_history_);axes[a,b].axvline(m.best_rounds_,color='red',ls='--');axes[a,b].set_title(name+' '+task);axes[a,b].set_xlabel('Round')
        fig.tight_layout();fig.savefig(FIG/'boosting_early_stopping.png',dpi=120);plt.close(fig)
        pd.DataFrame(rounds).to_csv(OUTPUT/'early_stopping.csv',index=False)
        pe=predict(fitr[nr],Xva,'regression');pc=predict(fitc[nc],Xva,'classification')
        cm=confusion_matrix(ycva,pc>=threshold,labels=[0,1]);pd.DataFrame(cm,index=['actual_0','actual_1'],columns=['pred_0','pred_1']).to_csv(OUTPUT/'confusion_matrix.csv')
        pd.DataFrame(group_audit(Xva,ycva,pc,threshold)).to_csv(OUTPUT/'group_audit.csv',index=False)
        fig,ax=plt.subplots(1,3,figsize=(14,4));ax[0].scatter(pe,yrva-pe,s=8,alpha=.5);ax[0].axhline(0);ax[0].set(xlabel='Predicted MWh',ylabel='Residual MWh',title='Holdout residuals')
        fpr,tpr,_=roc_curve(ycva,pc);ax[1].plot(fpr,tpr);ax[1].plot([0,1],[0,1],'--');ax[1].set(xlabel='FPR',ylabel='TPR',title='Holdout ROC')
        ax[2].imshow(cm,cmap='Blues');ax[2].set(xlabel='Predicted',ylabel='Actual',title=f'Warning threshold {threshold:.3f}')
        for i in range(2):
            for j in range(2):ax[2].text(j,i,int(cm[i,j]),ha='center',va='center')
        fig.tight_layout();fig.savefig(FIG/'evaluation.png',dpi=120);plt.close(fig)
        X,y,z=get_features_and_targets(train);Xt,ids=get_test_features(test)
        finalr=clone(selr[nr]['prototype']).fit(X,y);finalc=clone(selc[nc]['prototype']).fit(X,z)
        joblib.dump(finalr,ART/'final_energy.joblib');joblib.dump(finalc,ART/'final_overload.joblib')
        predictions=pd.DataFrame({'id':ids,'energy_mwh':predict(finalr,Xt,'regression'),'peak_overload':predict(finalc,Xt,'classification')})
        sample=pd.read_csv(SAMPLE_SUBMISSION_PATH);pred=sample[['id']].merge(predictions,on='id',validate='1:1')
        assert pred.shape==(1500,3) and pred.id.equals(sample.id) and pred.id.is_unique and np.isfinite(pred.to_numpy()).all() and pred.energy_mwh.ge(0).all() and pred.peak_overload.between(0,1).all()
        pred.to_csv(ROOT_DIR/'submissions/final_comparison_candidate.csv',index=False)
        np.testing.assert_allclose(predict(joblib.load(ART/'final_energy.joblib'),Xt,'regression'),predictions.energy_mwh)
        np.testing.assert_allclose(predict(joblib.load(ART/'final_overload.joblib'),Xt,'classification'),predictions.peak_overload)
        meta={'train_sha256':sha(TRAIN_PATH),'test_sha256':sha(TEST_PATH),'python':platform.python_version(),'sklearn':sklearn.__version__,'xgboost':xgboost.__version__,
              'regression_model':nr,'classification_model':nc,'regression_params':selr[nr]['params'],'classification_params':selc[nc]['params'],
              'threshold':threshold,'threshold_selection':'max F1 on development OOF; no test or holdout tuning',
              'cv_regression':selr[nr]['cv'],'cv_classification':selc[nc]['cv'],'holdout_regression':holdr[nr],
              'holdout_classification_at_threshold':classification_metrics(ycva,pc,threshold),'holdout_classification_at_0.5':holdc[nc],
              'cv_score':score(selr[nr]['cv']['R2'],selc[nc]['cv']['ROC_AUC']),'holdout_score':score(holdr[nr]['R2'],holdc[nc]['ROC_AUC']),
              'notes':'Grid selection and CV estimates reuse the same development folds; holdout is confirmation, not an independent external test. Group audit is descriptive, not a fairness guarantee.'}
        (OUTPUT/'metadata.json').write_text(json.dumps(meta,indent=2));(ART/'final_metadata.json').write_text(json.dumps(meta,indent=2))
        print('FINAL',json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':main()
