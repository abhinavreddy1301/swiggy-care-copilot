import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import audit_orders, clean_orders
from src.features import build_features
from src.prepare import prepare


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame(dict(
            order_id=list("ABCDE"), customer_id="C1", order_date="13-12-2026",
            order_value_inr=[80, 100, 110, 120, 900], items_count=2,
            restaurant_rating=[3, 4, None, 4, 5], customer_age=[20, None, 30, 40, 50],
            delivery_distance_km=[0, 3, 4, 7, 99], promised_eta_min=20,
            actual_delivery_min=[10, 20, 30, 40, 50], refund_requested=[0, 0, 1, 0, 1],
            city_tier="T1", cuisine_category="Thai", payment_mode="UPI", weather="Rain",
            membership_level=["Gold", "Silver", "Basic", "Silver", "Basic"],
        ))

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "data/raw"
            raw.mkdir(parents=True)
            orders = pd.concat([self.orders, self.orders.iloc[:1]])
            self.assertEqual(audit_orders(orders)["duplicates"], 1)
            orders.to_csv(raw / "orders.csv", index=False)
            (raw / "tickets.csv").write_text("text\nlate\n")
            (raw / "policies.md").write_text("# Fixture")
            prepare(root)
            data = pd.read_csv(root / "data/processed/orders_features.csv")
            self.assertEqual(data.order_id.tolist(), list("ABCDE"))
            self.assertFalse(data.isna().any().any())
            self.assertEqual(data.customer_age[1], 35)
            self.assertEqual(data.restaurant_rating[2], 4)
            self.assertEqual(data.is_high_value_order.sum(), 1)
            self.assertEqual(data.distance_band.tolist(), ["near", "near", "medium", "medium", "far"])
            self.assertEqual(data.membership_level_code.tolist(), [2, 1, 0, 1, 0])
            self.assertTrue(data.is_weekend.all())
            self.assertEqual(data.delay_ratio[0], -0.5)
            self.assertEqual(data.value_per_item[4], 450)
            self.assertIn("payment_mode_UPI", data)
            self.assertIn("Exact duplicates 1", (root / "docs/data_audit.md").read_text())
            self.assertIn("UPI | 6 | 33.33333", (root / "docs/eda_findings.md").read_text())

    def test_conflicts(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            clean_orders(self.orders.assign(order_id="A"))

    def test_invalid_inputs(self):
        for field, value in [("items_count", 0), ("promised_eta_min", 0),
                             ("membership_level", "Unknown"), ("delivery_distance_km", -1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_features(clean_orders(self.orders.assign(**{field: value})))
