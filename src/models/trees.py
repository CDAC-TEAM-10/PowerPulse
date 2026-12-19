"""Tree family on the shared fold-local preprocessor."""
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import BaggingRegressor, BaggingClassifier, RandomForestRegressor, RandomForestClassifier
from src.preprocessing import build_pipeline

def tree_candidates(classification=False):
    Tree=DecisionTreeClassifier if classification else DecisionTreeRegressor
    Bag=BaggingClassifier if classification else BaggingRegressor
    Forest=RandomForestClassifier if classification else RandomForestRegressor
    return {
        "Decision Tree": [
            ({"max_depth":d,"min_samples_leaf":l},build_pipeline(Tree(max_depth=d,min_samples_leaf=l,random_state=42)))
            for d,l in [(4,8),(8,5),(12,3)]
        ],
        "Bagging": [
            ({"max_depth":d,"max_samples":s,"n_estimators":60},
             build_pipeline(Bag(estimator=Tree(max_depth=d,min_samples_leaf=3,random_state=42),n_estimators=60,max_samples=s,bootstrap=True,oob_score=True,n_jobs=2,random_state=42)))
            for d,s in [(8,.8),(12,1.)]
        ],
        "Random Forest": [
            ({"max_depth":d,"min_samples_leaf":l,"n_estimators":80},
             build_pipeline(Forest(n_estimators=80,max_depth=d,min_samples_leaf=l,max_features=.8,bootstrap=True,oob_score=True,n_jobs=2,random_state=42)))
            for d,l in [(10,3),(None,2)]
        ]
    }
