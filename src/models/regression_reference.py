"""Rugved regression notebook models, reused for common split comparison."""
from pathlib import Path
import json, hashlib, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
import joblib
from joblib import wrap_non_picklable_objects
from threadpoolctl import threadpool_limits
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, ParameterGrid
from sklearn.metrics import (r2_score, mean_absolute_error, root_mean_squared_error,
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_curve, roc_curve, confusion_matrix)

SEED, AS_OF_YEAR = 42, 2026
NUM = ['floor_area_m2','year_built','floors','occupancy_pct','month','avg_temp_c',
       'humidity_pct','led_lighting_pct','ev_chargers']
CAT = ['building_type','city','day_type','solar_panels','hvac_type','insulation']
FEATURES = NUM + CAT

# Joblib bundles this function by value, so loading a fitted model needs no local module.
@wrap_non_picklable_objects
def domain(frame, year, design):
    import numpy as np
    import pandas as pd
    d = frame.copy()
    d['building_age'] = year - d.pop('year_built')
    d['cooling_degrees'] = (d.avg_temp_c - 22).clip(lower=0)
    angle = 2*np.pi*(d.pop('month')-1)/12
    d['month_sin'], d['month_cos'] = np.sin(angle), np.cos(angle)
    d['log_area'] = np.log(d.floor_area_m2 / 6000.)
    # Center continuous factors for interpretable interaction references.
    size, heat, occ = d.log_area, d.cooling_degrees - 6, (d.occupancy_pct - 70)/10
    terms = {}
    for kind in ['Hospital','Hotel','Mall','Office','Warehouse']:
        b = (d.building_type == kind).astype(float)
        for day in ['Saturday','Sunday']:
            flag = b * (d.day_type == day)
            terms[f'{kind} x {day}'] = flag
            if design=='poly' and kind=='Office':
                terms[f'{kind} x {day} x log_area'] = flag*size
        if design!='risk':
            terms[f'{kind} x log_area'] = b*size
        if design=='poly':
            terms[f'{kind} x cooling'] = b*heat
            terms[f'{kind} x occupancy'] = b*occ
    if design=='poly':
        for col, levels in [('hvac_type',['Central','VRF','No HVAC']),
                            ('insulation',['Poor','Good']),('solar_panels',[1])]:
            for level in levels:
                flag = (d[col]==level).astype(float)
                label = 'solar' if col=='solar_panels' else level
                terms[f'{label} x cooling'] = flag*heat
                terms[f'{label} x log_area'] = flag*size
        # Avoid simultaneously fitting area and a quadratic in log(area).
        d = d.drop(columns='floor_area_m2')
    if design=='risk':
        d = d.drop(columns='floor_area_m2')
    return pd.concat([d, pd.DataFrame(terms, index=d.index)], axis=1)

def preprocessing(design):
    impute = ColumnTransformer([
        ('numbers',SimpleImputer(strategy='median'),NUM),
        ('categories',SimpleImputer(strategy='most_frequent'),CAT)
    ],verbose_feature_names_out=False).set_output(transform='pandas')
    engineer = FunctionTransformer(domain, kw_args={'year':AS_OF_YEAR,'design':design})
    factors = OneHotEncoder(drop=['Residential','Delhi','Weekday',0,'Split','Average'],
                           handle_unknown='ignore', sparse_output=False)
    blocks = [('categories',factors,CAT)]
    if design=='poly':
        key = ['log_area','cooling_degrees','occupancy_pct','humidity_pct','led_lighting_pct','ev_chargers']
        blocks.append(('degree2',Pipeline([
            ('center',StandardScaler()),('expand',PolynomialFeatures(degree=2,include_bias=False)),
            ('scale',StandardScaler())]),key))
    encode = ColumnTransformer(blocks,remainder=StandardScaler(),verbose_feature_names_out=False)
    return Pipeline([('impute',impute),('domain',engineer),('encode',encode)])

def assemble(pre, estimator):
    return Pipeline([('features', pre), ('model',estimator)])

@wrap_non_picklable_objects
def raw_mwh(values):
    return values

@wrap_non_picklable_objects
def valid_mwh(values):
    import numpy as np
    return np.maximum(values, 0.)

@wrap_non_picklable_objects
def from_log_mwh(values):
    import numpy as np
    return np.maximum(np.expm1(values), 0.)

def regression(name, scale, params):
    choices = {'Linear':LinearRegression(), 'Polynomial':Ridge(), 'Ridge':Ridge(),
               'Lasso':Lasso(max_iter=30000,tol=1e-6),
               'Elastic Net':ElasticNet(max_iter=30000,tol=1e-6)}
    model = choices[name].set_params(**params)
    if scale=='Log':
        return TransformedTargetRegressor(regressor=model,func=np.log1p,inverse_func=from_log_mwh)
    return TransformedTargetRegressor(regressor=model,func=raw_mwh,inverse_func=valid_mwh)

def logistic(C):
    return LogisticRegression(C=float(C),solver='lbfgs',max_iter=3000,tol=1e-8,random_state=SEED)

