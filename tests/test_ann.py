import pandas as pd

from src.models.ann import PowerPulseFeatureEngineer, feature_frame


def test_feature_engineering_adds_prediction_time_safe_columns():
    raw = pd.DataFrame(
        {
            "id": [1], "building_type": ["Office"], "floor_area_m2": [1000],
            "year_built": [2000], "floors": [5], "occupancy_pct": [80], "month": [6],
            "city": ["Pune"], "avg_temp_c": [30.0], "humidity_pct": [50],
            "day_type": ["Weekday"], "solar_panels": [1], "hvac_type": ["Central"],
            "insulation": ["Average"], "led_lighting_pct": [50], "ev_chargers": [0],
            "energy_mwh": [1.0], "peak_overload": [0],
        }
    )
    transformed = PowerPulseFeatureEngineer().fit_transform(feature_frame(raw))
    assert transformed.loc[0, "building_age"] == 26
    assert transformed.loc[0, "area_per_floor"] == 200
    assert transformed.loc[0, "cooling_degrees_c"] == 8
    assert "energy_mwh" not in transformed.columns
    assert "peak_overload" not in transformed.columns
