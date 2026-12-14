"""Score completed orders from the cleaned CSV schema."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .features import build_features, CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.2


@lru_cache(maxsize=2)
def load_model(version="v2"):
    if version not in ("v1", "v2"):
        raise ValueError("Unknown risk model version")
    return joblib.load(ROOT / "models" / f"model_{version}.pkl")


@lru_cache(maxsize=1)
def _segments():
    return pd.read_csv(ROOT / "data/processed/customer_segments.csv", index_col="customer_id").segment


def _score(orders):
    model = load_model()
    data = orders.drop(columns=["refund_requested"], errors="ignore").copy()
    data["order_date"] = pd.to_datetime(data.order_date, format="%Y-%m-%d")
    data["segment"] = data.customer_id.map(_segments())
    if data.segment.isna().any():
        raise ValueError("Unknown customer_id, no segment available")
    features = build_features(data)
    expected = model.feature_names_in_
    for field in CATEGORIES:
        valid = {name[len(field)+1:] for name in expected if name.startswith(field + "_")}
        if not data[field].isin(valid).all():
            raise ValueError(f"Unknown {field}")
    # A single order generates only one dummy column per category.
    for name in expected:
        if name not in features and any(name.startswith(c + "_") for c in CATEGORIES):
            features[name] = 0
    return model.predict_proba(features.loc[:, expected])[:, 1]


def predict_one(order_dict):
    return float(_score(pd.DataFrame([order_dict]))[0])


def predict_batch(input_csv, output_csv):
    orders = pd.read_csv(input_csv)
    probabilities = _score(orders)
    orders["risk_probability"] = probabilities
    orders["risk_flag"] = probabilities >= RISK_THRESHOLD
    orders.to_csv(output_csv, index=False)
    return probabilities
