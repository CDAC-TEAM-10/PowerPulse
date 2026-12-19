"""Neural-network models for PowerPulse.

The module deliberately owns the ANN preprocessing path. Every imputer,
encoder and scaler is fitted only inside its training fold when the returned
estimator is cross-validated, preventing preprocessing leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMN = "id"
ENERGY_TARGET = "energy_mwh"
OVERLOAD_TARGET = "peak_overload"
CATEGORICAL_COLUMNS = ["building_type", "city", "day_type", "hvac_type", "insulation"]
RAW_NUMERIC_COLUMNS = [
    "floor_area_m2", "year_built", "floors", "occupancy_pct", "month", "avg_temp_c",
    "humidity_pct", "solar_panels", "led_lighting_pct", "ev_chargers",
]
NUMERIC_COLUMNS = [
    *RAW_NUMERIC_COLUMNS, "building_age",
    "area_per_floor", "occupied_floor_area", "cooling_degrees_c", "temperature_squared",
    "month_sin", "month_cos", "is_weekend",
]
RAW_FEATURE_COLUMNS = [*CATEGORICAL_COLUMNS, *RAW_NUMERIC_COLUMNS]


@dataclass(frozen=True)
class ANNHyperparameters:
    """Compact, regularised MLP configuration selected on a training holdout."""

    hidden_layer_sizes: tuple[int, ...] = (128, 64)
    alpha: float = 0.003
    learning_rate_init: float = 0.0007
    max_iter: int = 500
    validation_fraction: float = 0.15
    n_iter_no_change: int = 25
    random_state: int = 42


class PowerPulseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic, prediction-time-safe features to a feature frame."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "PowerPulseFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        required = {
            "floor_area_m2", "year_built", "floors", "occupancy_pct", "month",
            "avg_temp_c", "day_type",
        }
        missing = required.difference(X.columns)
        if missing:
            raise ValueError(f"Missing required ANN feature columns: {sorted(missing)}")

        result = X.copy()
        area = pd.to_numeric(result["floor_area_m2"], errors="coerce")
        floors = pd.to_numeric(result["floors"], errors="coerce").replace(0, np.nan)
        occupancy = pd.to_numeric(result["occupancy_pct"], errors="coerce")
        temperature = pd.to_numeric(result["avg_temp_c"], errors="coerce")
        month = pd.to_numeric(result["month"], errors="coerce")
        result["building_age"] = 2026 - pd.to_numeric(result["year_built"], errors="coerce")
        result["area_per_floor"] = area / floors
        result["occupied_floor_area"] = area * occupancy / 100
        result["cooling_degrees_c"] = (temperature - 22).clip(lower=0)
        result["temperature_squared"] = temperature**2
        result["month_sin"] = np.sin(2 * np.pi * month / 12)
        result["month_cos"] = np.cos(2 * np.pi * month / 12)
        result["is_weekend"] = result["day_type"].isin(["Saturday", "Sunday"]).astype(int)
        return result


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return raw model inputs, removing IDs and targets when present."""
    excluded = {ID_COLUMN, ENERGY_TARGET, OVERLOAD_TARGET}
    features = frame.drop(columns=[column for column in excluded if column in frame], errors="ignore")
    missing = sorted(set(RAW_FEATURE_COLUMNS).difference(features.columns))
    if missing:
        raise ValueError(f"Missing required ANN raw feature columns: {missing}")
    return features


def build_preprocessor() -> ColumnTransformer:
    """Build an all-dense preprocessor appropriate for sklearn MLPs."""
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_COLUMNS), ("categorical", categorical, CATEGORICAL_COLUMNS)],
        remainder="drop",
        sparse_threshold=0,
    )


def _pipeline(mlp: MLPRegressor | MLPClassifier) -> Pipeline:
    return Pipeline(
        [("features", PowerPulseFeatureEngineer()), ("preprocess", build_preprocessor()), ("mlp", mlp)]
    )


def build_energy_ann(config: ANNHyperparameters | None = None) -> TransformedTargetRegressor:
    """Create a log-target MLP regressor that returns predictions in MWh."""
    config = config or ANNHyperparameters()
    mlp = MLPRegressor(
        hidden_layer_sizes=config.hidden_layer_sizes,
        alpha=config.alpha,
        learning_rate_init=config.learning_rate_init,
        max_iter=config.max_iter,
        early_stopping=True,
        validation_fraction=config.validation_fraction,
        n_iter_no_change=config.n_iter_no_change,
        random_state=config.random_state,
    )
    return TransformedTargetRegressor(
        regressor=_pipeline(mlp), func=np.log1p, inverse_func=np.expm1, check_inverse=False
    )


def build_overload_ann(config: ANNHyperparameters | None = None) -> Pipeline:
    """Create an overload-probability MLP classifier."""
    config = config or ANNHyperparameters(
        hidden_layer_sizes=(64, 32), alpha=0.0005, learning_rate_init=0.001
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=config.hidden_layer_sizes,
        alpha=config.alpha,
        learning_rate_init=config.learning_rate_init,
        max_iter=config.max_iter,
        early_stopping=True,
        validation_fraction=config.validation_fraction,
        n_iter_no_change=config.n_iter_no_change,
        random_state=config.random_state,
    )
    return _pipeline(mlp)


def fit_ann_models(train: pd.DataFrame) -> tuple[TransformedTargetRegressor, Pipeline]:
    """Fit both final ANN pipelines on labelled data only."""
    if not {ENERGY_TARGET, OVERLOAD_TARGET}.issubset(train.columns):
        raise ValueError("Training data must include energy_mwh and peak_overload targets.")
    X = feature_frame(train)
    return (
        build_energy_ann().fit(X, train[ENERGY_TARGET]),
        build_overload_ann().fit(X, train[OVERLOAD_TARGET]),
    )


def save_ann_models(
    energy_model: TransformedTargetRegressor, overload_model: Pipeline, artifacts_dir: str | Path
) -> tuple[Path, Path]:
    """Persist the complete fitted preprocessing-and-model pipelines together."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    energy_path = artifacts_dir / "ann_energy_regressor.joblib"
    overload_path = artifacts_dir / "ann_overload_classifier.joblib"
    joblib.dump(energy_model, energy_path)
    joblib.dump(overload_model, overload_path)
    return energy_path, overload_path


def load_ann_models(artifacts_dir: str | Path) -> tuple[TransformedTargetRegressor, Pipeline]:
    """Load the two fitted ANN pipelines saved by :func:`save_ann_models`."""
    artifacts_dir = Path(artifacts_dir)
    return (
        joblib.load(artifacts_dir / "ann_energy_regressor.joblib"),
        joblib.load(artifacts_dir / "ann_overload_classifier.joblib"),
    )


def warning_labels(probability: np.ndarray, threshold: float) -> np.ndarray:
    """Convert overload probabilities to warning labels at a stored threshold."""
    if not 0 < threshold < 1:
        raise ValueError("Warning threshold must be strictly between zero and one.")
    return np.asarray(probability) >= threshold


def ann_predictions(
    test: pd.DataFrame, energy_model: TransformedTargetRegressor, overload_model: Pipeline
) -> pd.DataFrame:
    """Return a submission-compatible prediction table with probabilities."""
    if ID_COLUMN not in test.columns:
        raise ValueError("Test data must include an id column.")
    X = feature_frame(test)
    return pd.DataFrame(
        {
            ID_COLUMN: test[ID_COLUMN].to_numpy(),
            ENERGY_TARGET: np.clip(energy_model.predict(X), 0, None),
            OVERLOAD_TARGET: overload_model.predict_proba(X)[:, 1],
        }
    )
