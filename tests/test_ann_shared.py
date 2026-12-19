"""Smoke tests for the shared ANN pipelines (no case-study data needed)."""
import unittest
import numpy as np
import pandas as pd
from src.models.ann import ANNHyperparameters
from src.models.ann_shared import build_shared_energy_ann, build_shared_overload_ann
from src.config import FEATURE_COLUMNS


class TestSharedANN(unittest.TestCase):
    def test_fit_predict_and_unknown_category(self):
        n = 80
        i = np.arange(n)
        x = pd.DataFrame({
            "floor_area_m2": 1000 + 100 * i, "year_built": 1990 + i % 30,
            "floors": 1 + i % 8, "occupancy_pct": 40 + i % 61,
            "month": 1 + i % 12, "avg_temp_c": 20.0 + i % 15,
            "humidity_pct": 50 + i % 40, "solar_panels": i % 2,
            "led_lighting_pct": i % 100, "ev_chargers": i % 3,
            "building_type": np.where(i % 2, "Office", "Mall"),
            "city": np.where(i % 2, "Delhi", "Mumbai"),
            "day_type": np.where(i % 2, "Weekday", "Sunday"),
            "hvac_type": "Central", "insulation": "Average",
        })[FEATURE_COLUMNS]
        x.loc[3, "avg_temp_c"] = np.nan
        y_reg = 0.3 + x.floor_area_m2 / 2000
        y_clf = i % 2
        cfg = ANNHyperparameters(hidden_layer_sizes=(8,), max_iter=15,
                                 validation_fraction=0.25, n_iter_no_change=3)
        reg = build_shared_energy_ann(cfg).fit(x, y_reg)
        clf = build_shared_overload_ann(cfg).fit(x, y_clf)
        sample = x.iloc[:3].copy()
        sample.loc[0, "city"] = "Unseen"
        pred = reg.predict(sample)
        proba = clf.predict_proba(sample)[:, 1]
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(np.isfinite(proba).all())
        self.assertTrue(((proba >= 0) & (proba <= 1)).all())
        self.assertIn("preprocessor", reg.regressor_.named_steps)
        self.assertIn("preprocessor", clf.named_steps)


if __name__ == "__main__":
    unittest.main()
