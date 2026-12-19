"""AdaBoost and XGBoost with fold-local early stopping and refit."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_squared_error
from xgboost import XGBClassifier, XGBRegressor
from src.preprocessing import build_preprocessor

class EarlyStoppedBoost(BaseEstimator):
    def __init__(self, kind="xgb", classification=False, depth=3, learning_rate=.05, max_rounds=180, patience=15):
        self.kind=kind
        self.classification=classification
        self.depth=depth
        self.learning_rate=learning_rate
        self.max_rounds=max_rounds
        self.patience=patience
    def _make(self, rounds, stopping=False):
        if self.kind=="xgb":
            klass=XGBClassifier if self.classification else XGBRegressor
            args=dict(n_estimators=rounds,max_depth=self.depth,learning_rate=self.learning_rate,
                      subsample=.85,colsample_bytree=.85,reg_lambda=2,random_state=42,n_jobs=2,
                      tree_method="hist",eval_metric="auc" if self.classification else "rmse")
            if stopping:args["early_stopping_rounds"]=self.patience
            return klass(**args)
        tree=(DecisionTreeClassifier if self.classification else DecisionTreeRegressor)(max_depth=self.depth,random_state=42)
        return (AdaBoostClassifier if self.classification else AdaBoostRegressor)(
            estimator=tree,n_estimators=rounds,learning_rate=self.learning_rate,random_state=42)
    def fit(self,X,y):
        y=np.asarray(y)
        a,b,ya,yb=train_test_split(X,y,test_size=.15,random_state=42,stratify=y if self.classification else None)
        prep=build_preprocessor();xa=prep.fit_transform(a);xb=prep.transform(b)
        if self.kind=="xgb":
            m=self._make(self.max_rounds,True).fit(xa,ya,eval_set=[(xb,yb)],verbose=False)
            self.best_rounds_=int(m.best_iteration)+1
            self.stop_history_=list(next(iter(m.evals_result()["validation_0"].values())))
        else:
            m=self._make(self.max_rounds).fit(xa,ya)
            seq=m.staged_predict_proba(xb) if self.classification else m.staged_predict(xb)
            best=-np.inf;best_i=1;history=[]
            for i,p in enumerate(seq,1):
                score=roc_auc_score(yb,p[:,1]) if self.classification else -np.sqrt(mean_squared_error(yb,p))
                history.append(float(score))
                if score>best+1e-6:best=score;best_i=i
                if i-best_i>=self.patience:break
            self.best_rounds_=best_i; self.stop_history_=history
        # Refitting on all usable fold rows after selecting a round count; held-out outer fold never enters fitting.
        self.preprocessor_=build_preprocessor()
        self.model_=self._make(self.best_rounds_).fit(self.preprocessor_.fit_transform(X),y)
        if self.classification:self.classes_=self.model_.classes_
        return self
    def predict(self,X):return self.model_.predict(self.preprocessor_.transform(X))
    def predict_proba(self,X):return self.model_.predict_proba(self.preprocessor_.transform(X))

def boosting_candidates(classification=False):
    return {
        "AdaBoost": [({"depth":d,"learning_rate":r},EarlyStoppedBoost("ada",classification,d,r,100,12)) for d,r in [(2,.08),(4,.05)]],
        "XGBoost": [({"depth":d,"learning_rate":r},EarlyStoppedBoost("xgb",classification,d,r,220,15)) for d,r in [(3,.06),(5,.04)]]
    }
