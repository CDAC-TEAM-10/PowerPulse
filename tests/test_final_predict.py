import unittest
import numpy as np
from src.config import FEATURE_COLUMNS
from src.final_predict import predict_one

class Energy:
    def predict(self,X):
        assert list(X)==FEATURE_COLUMNS
        return np.array([2.25])
class Risk:
    def predict_proba(self,X):return np.array([[.3,.7]])
class TestFinalPredict(unittest.TestCase):
    def test_valid_prediction(self):
        p=predict_one(dict.fromkeys(FEATURE_COLUMNS,1),(Energy(),Risk(),{'threshold':.5}))
        self.assertAlmostEqual(p['energy_mwh'],2.25)
        self.assertAlmostEqual(p['peak_overload'],.7)
        self.assertTrue(p['warning'])
    def test_missing_features(self):
        with self.assertRaises(ValueError):predict_one({},(Energy(),Risk(),{'threshold':.5}))
