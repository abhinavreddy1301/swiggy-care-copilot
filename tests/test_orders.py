import unittest
import pandas as pd

from src.train import split


class GeneratedDataTest(unittest.TestCase):
    def test_reference_data(self):
        orders = pd.read_csv("data/processed/orders_model.csv")
        self.assertEqual(len(orders), 4000)
        self.assertTrue(orders.order_id.is_unique)
        self.assertFalse(orders.isna().any().any())
        self.assertEqual(orders.customer_id.nunique(), 1048)
        self.assertEqual(orders.groupby("customer_id").segment.nunique().max(), 1)
        self.assertEqual(orders.is_high_value_order.sum(), 410)
        train, test, y, target = split(orders)
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertFalse({"order_id", "customer_id", "refund_requested"} & set(train))
        self.assertEqual((len(y), len(target), y.sum(), target.sum()), (3200, 800, 342, 85))
