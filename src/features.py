"""Unscaled order features for subsequent modelling."""
import numpy as np
import pandas as pd

CATEGORIES = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(df):
    if (df[["items_count", "promised_eta_min"]] <= 0).any().any():
        raise ValueError("items_count and promised_eta_min must be positive")
    result = df.copy()
    dates = df.order_date.dt
    result["order_month"] = dates.month
    result["order_dayofweek"] = dates.dayofweek
    result["is_weekend"] = dates.dayofweek >= 5
    result["delay_min"] = df.actual_delivery_min - df.promised_eta_min
    result["delay_ratio"] = result.delay_min / df.promised_eta_min
    result["value_per_item"] = df.order_value_inr / df.items_count
    result["distance_band"] = pd.cut(
        df.delivery_distance_km, [0, 3, 7, np.inf],
        labels=["near", "medium", "far"], include_lowest=True,
    )
    result["membership_level_code"] = df.membership_level.map(
        {"Basic": 0, "Silver": 1, "Gold": 2}
    )
    if result.isna().any().any():
        raise ValueError("Check membership levels, distances and missing inputs")
    return pd.get_dummies(result, columns=CATEGORIES, dtype=int)
