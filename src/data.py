"""Read and clean synthetic orders without modifying raw inputs."""
import pandas as pd


def read_orders(path):
    return pd.read_csv(path, dtype={"order_id": str, "customer_id": str})


def read_tickets(path):
    return pd.read_csv(path)


def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(include="number"),
    }


def outliers(values):
    low, high = values.quantile([0.25, 0.75])
    margin = 1.5 * (high - low)
    return (values < low - margin) | (values > high + margin)


def clean_orders(df, date_format="%d-%m-%Y"):
    orders = df.drop_duplicates(ignore_index=True).copy()
    if orders.order_id.duplicated().any():
        raise ValueError("Conflicting rows for the same order_id")
    orders["order_date"] = pd.to_datetime(orders.order_date, format=date_format)
    for column in ("restaurant_rating", "customer_age"):
        orders[column] = orders[column].fillna(orders[column].median())
    if orders.isna().any().any():
        raise ValueError("Unresolved missing values after cleaning")
    orders["is_high_value_order"] = outliers(orders.order_value_inr)
    return orders
