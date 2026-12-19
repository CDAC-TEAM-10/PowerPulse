"""Validated inference for saved selected-pair pipelines."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.config import FEATURE_COLUMNS,ARTIFACTS_DIR

def load_models(directory=ARTIFACTS_DIR):
    directory=Path(directory)
    meta=json.loads((directory/'final_metadata.json').read_text())
    return joblib.load(directory/'final_energy.joblib'),joblib.load(directory/'final_overload.joblib'),meta

def predict_one(values,models):
    missing=set(FEATURE_COLUMNS)-set(values)
    if missing:raise ValueError(f"Missing inputs: {sorted(missing)}")
    X=pd.DataFrame([values])[FEATURE_COLUMNS]
    energy,overload,meta=models
    p=float(np.maximum(energy.predict(X)[0],0));q=float(overload.predict_proba(X)[0,1])
    if not np.isfinite(p) or not np.isfinite(q) or not 0<=q<=1:raise ValueError("Invalid model prediction")
    return {'energy_mwh':p,'peak_overload':q,'warning':q>=float(meta['threshold'])}
