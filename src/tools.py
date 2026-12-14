"""Read-only care tools."""
from functools import lru_cache
import re

import pandas as pd

from .predict import predict_one, RISK_THRESHOLD
from .rag import ROOT, retrieve


@lru_cache(maxsize=1)
def orders():
    return pd.read_csv(ROOT / "data/processed/orders_clean.csv").set_index("order_id", drop=False)


def _lookup(order_id):
    if not isinstance(order_id, str) or not re.fullmatch(r"ORD[0-9]{6}", order_id):
        return {"error": "Malformed order ID"}
    if order_id not in orders().index:
        return {"error": "Order not found"}
    return orders().loc[order_id].to_dict()


def get_order_details(order_id):
    """Return delivery and payment facts for one known order."""
    row = _lookup(order_id)
    if "error" in row:
        return row
    keys = ("order_id", "city", "payment_mode", "promised_eta_min", "actual_delivery_min",
            "order_value_inr", "membership_level")
    return {**{k: row[k] for k in keys}, "delay_min": row["actual_delivery_min"] - row["promised_eta_min"]}


def check_delay_compensation(order_id):
    """Apply the inclusive 30 and 60 minute P01 wallet-credit thresholds."""
    row = _lookup(order_id)
    if "error" in row:
        return row
    delay = row["actual_delivery_min"] - row["promised_eta_min"]
    return dict(order_id=order_id, delay_min=delay, amount_inr=100 if delay >= 60 else
                50 if delay >= 30 else 0, policy_id="P01")


def predict_refund_risk(order_id):
    """Score a known order with the version 2 risk pipeline."""
    row = _lookup(order_id)
    if "error" in row:
        return row
    p = predict_one(row)
    return dict(probability=p, flagged=p >= RISK_THRESHOLD)


def search_policy(query):
    """Return the three highest-scoring handbook sections."""
    return {"results": retrieve(query)}
