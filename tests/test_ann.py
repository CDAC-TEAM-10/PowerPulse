import numpy as np
import pandas as pd
import pytest

from src.models.ann import (
    ANNHyperparameters,
    PowerPulseFeatureEngineer,
    ann_predictions,
    build_energy_ann,
    build_overload_ann,
    feature_frame,
    load_ann_models,
    save_ann_models,
    warning_labels,
)


def raw_frame(rows: int = 60, labelled: bool = True) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "id": range(rows),
            "building_type": np.where(np.arange(rows) % 2, "Office", "Retail"),
            "floor_area_m2": np.linspace(1000, 5000, rows),
            "year_built": np.where(np.arange(rows) % 2, 2000, 2010),
            "floors": np.where(np.arange(rows) % 3, 5, 10),
            "occupancy_pct": np.linspace(40, 95, rows),
            "month": (np.arange(rows) % 12) + 1,
            "city": np.where(np.arange(rows) % 2, "Pune", "Mumbai"),
            "avg_temp_c": np.linspace(20, 35, rows),
            "humidity_pct": np.linspace(35, 75, rows),
            "day_type": np.where(np.arange(rows) % 7 < 5, "Weekday", "Sunday"),
            "solar_panels": np.arange(rows) % 2,
            "hvac_type": np.where(np.arange(rows) % 2, "Central", "Split"),
            "insulation": np.where(np.arange(rows) % 2, "Good", "Average"),
            "led_lighting_pct": np.linspace(20, 90, rows),
            "ev_chargers": np.arange(rows) % 3,
        }
    )
    if labelled:
        frame["energy_mwh"] = 1 + frame["floor_area_m2"] / 500
        frame["peak_overload"] = (np.arange(rows) % 2).astype(int)
    return frame


def fast_config() -> ANNHyperparameters:
    return ANNHyperparameters(
        hidden_layer_sizes=(4,), max_iter=10, validation_fraction=0.25, n_iter_no_change=3
    )


def test_feature_engineering_adds_prediction_time_safe_columns():
    raw = raw_frame(rows=1)
    raw.loc[0, "floor_area_m2"] = 1000
    raw.loc[0, "year_built"] = 2000
    raw.loc[0, "floors"] = 5
    raw.loc[0, "occupancy_pct"] = 80
    raw.loc[0, "month"] = 6
    raw.loc[0, "avg_temp_c"] = 30
    transformed = PowerPulseFeatureEngineer().fit_transform(feature_frame(raw))
    assert transformed.loc[0, "building_age"] == 26
    assert transformed.loc[0, "area_per_floor"] == 200
    assert transformed.loc[0, "cooling_degrees_c"] == 8
    assert "energy_mwh" not in transformed.columns
    assert "peak_overload" not in transformed.columns


def test_feature_frame_rejects_missing_raw_columns():
    with pytest.raises(ValueError, match="Missing required ANN raw feature columns"):
        feature_frame(raw_frame().drop(columns="city"))


def test_models_predict_unknown_categories_and_round_trip(tmp_path):
    train = raw_frame()
    X = feature_frame(train)
    energy_model = build_energy_ann(fast_config()).fit(X, train["energy_mwh"])
    overload_model = build_overload_ann(fast_config()).fit(X, train["peak_overload"])
    test = raw_frame(rows=4, labelled=False)
    test.loc[0, ["building_type", "city", "hvac_type"]] = ["Hospital", "Delhi", "Other"]

    before = ann_predictions(test, energy_model, overload_model)
    save_ann_models(energy_model, overload_model, tmp_path)
    loaded_energy, loaded_overload = load_ann_models(tmp_path)
    after = ann_predictions(test, loaded_energy, loaded_overload)

    assert list(before.columns) == ["id", "energy_mwh", "peak_overload"]
    assert np.isfinite(before[["energy_mwh", "peak_overload"]].to_numpy()).all()
    assert before["energy_mwh"].ge(0).all()
    assert before["peak_overload"].between(0, 1).all()
    pd.testing.assert_frame_equal(before, after)


def test_warning_labels_requires_a_valid_probability_threshold():
    assert warning_labels(np.array([0.2, 0.5]), 0.5).tolist() == [False, True]
    with pytest.raises(ValueError, match="strictly between"):
        warning_labels(np.array([0.2]), 1.0)
