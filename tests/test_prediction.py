from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.predict import load_model, predict_batch, predict_one, RISK_THRESHOLD
from src.train import split


class PredictionTest(unittest.TestCase):
    def test_versions_and_parity(self):
        orders = pd.read_csv("data/processed/orders_clean.csv")
        x, holdout, _, y = split(pd.read_csv("data/processed/orders_model.csv"))
        self.assertTrue(hasattr(load_model("v1"), "predict_proba"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "risk.csv"
            p = predict_batch("data/processed/orders_clean.csv", path)
            saved = pd.read_csv(path)
            np.testing.assert_allclose(saved.risk_probability, p, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(saved.risk_flag, p >= RISK_THRESHOLD)
        expected = load_model("v2").predict_proba(holdout)[:, 1]
        np.testing.assert_allclose(p[holdout.index], expected, atol=1e-9, rtol=0)
        sample = orders.sample(20, random_state=42).drop(columns="refund_requested")
        single = [predict_one(row) for row in sample.to_dict("records")]
        np.testing.assert_allclose(single, p[sample.index], atol=1e-9, rtol=0)
        def cost(t):
            return 15 * ((expected >= t) & (y == 0)).sum() + 120 * ((expected < t) & (y == 1)).sum()
        self.assertEqual(RISK_THRESHOLD, min([.2, .3, .4, .5], key=cost))

    def test_unknown_customer(self):
        row = pd.read_csv("data/processed/orders_clean.csv").iloc[0].to_dict()
        with self.assertRaisesRegex(ValueError, "Unknown customer"):
            predict_one(dict(row, customer_id="unknown"))
