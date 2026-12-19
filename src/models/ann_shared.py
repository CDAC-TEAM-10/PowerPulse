"""ANN integration using the common PowerPulse preprocessing pipeline.

The original ANN implementation remains available as the leaderboard benchmark.
"""
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
import numpy as np

from src.models.ann import (
    ANNHyperparameters, build_energy_ann, build_overload_ann,
)
from src.preprocessing import build_pipeline


def build_shared_energy_ann(config: ANNHyperparameters | None = None):
    original = build_energy_ann(config)
    estimator = clone(original.regressor.named_steps["mlp"])
    return TransformedTargetRegressor(
        regressor=build_pipeline(estimator, scale_numeric=True),
        func=np.log1p, inverse_func=np.expm1, check_inverse=False,
    )


def build_shared_overload_ann(config: ANNHyperparameters | None = None):
    original = build_overload_ann(config)
    estimator = clone(original.named_steps["mlp"])
    return build_pipeline(estimator, scale_numeric=True)
