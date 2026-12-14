"""Generate processed tables and Markdown reports from the raw files."""
import argparse
from pathlib import Path

import pandas as pd

from .data import audit_orders, clean_orders, outliers, read_orders, read_tickets
from .features import build_features


def table(frame):
    def row(values):
        return "| " + " | ".join(str(v).replace("|", r"\|") for v in values) + " |"

    frame = frame.round(5).reset_index()
    return "\n".join([row(frame.columns), row(["---"] * len(frame.columns)),
                      *map(row, frame.itertuples(index=False, name=None))])


def eda(df):
    values = df[["order_value_inr", "delivery_distance_km",
                 "actual_delivery_min", "restaurant_rating"]]
    summary = values.describe().T[["min", "25%", "50%", "75%", "max"]]
    summary["outliers"] = values.apply(outliers).sum()
    summary["skew"] = values.skew()
    skew = summary["skew"].abs().dropna()
    reason = (f"{skew.idxmax()} has the largest absolute sample skewness ({skew.max():.3f})."
              if len(skew) else "Sample skewness is undefined for all four columns.")
    correlations = df.select_dtypes("number").corr()["refund_requested"]
    correlations = correlations.sort_values(key=abs, ascending=False)
    sections = ["# Raw orders", "## Distribution and 1.5 × IQR outliers",
                table(summary), reason, "## Pearson correlation with refund_requested",
                table(correlations.to_frame("r"))]
    for col in ["city_tier", "payment_mode", "weather"]:
        rates = df.groupby(col).refund_requested.agg(["size", "mean"])
        rates["refund_percent"] = 100 * rates.pop("mean")
        sections.extend([f"## Refund rate by {col}", table(rates)])
    return "\n\n".join(sections)


def prepare(root=Path("."), date_format="%d-%m-%Y"):
    raw = root / "data/raw"
    orders = read_orders(raw / "orders.csv")
    tickets = read_tickets(raw / "tickets.csv")
    policies = (raw / "policies.md").read_text(encoding="utf8")
    if tickets.empty or not policies.strip() or orders.empty:
        raise ValueError("Expected nonempty orders, tickets and policies")
    audit = audit_orders(orders)
    clean = clean_orders(orders, date_format)
    features = build_features(clean)
    columns = pd.DataFrame({"dtype": audit["dtypes"], "missing": audit["missing"]})
    report = f"""# Data audit

Raw orders shape {audit['shape']}. Exact duplicates {audit['duplicates']}.
Clean orders {len(clean)}. Tickets {len(tickets)}.

{table(columns)}

## Numeric summary

{table(audit['describe'].T)}

## Cleaning decisions

After removing exact duplicates, medians resist extremes in restaurant ratings
({clean.restaurant_rating.median():g}) and customer ages ({clean.customer_age.median():g}).
We retain {clean.is_high_value_order.sum()} orders outside the 1.5 × IQR fences.
Unusual INR amounts may represent legitimate orders relevant to refund risk.

Distance bands in km are [0, 3], (3, 7] and (7, infinity).
Alphabetical encoding would rank Gold below Silver. The explicit codes Basic 0,
Silver 1 and Gold 2 preserve the actual progression of benefits.

The brief uses all rows for cleaning and planned segmentation. This simplification
can leak test distribution information. In production fit these statistics and
scalers on training rows only. No scaling occurs here.
"""
    findings = eda(orders)
    output = root / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    clean.to_csv(output / "orders_clean.csv", index=False)
    features.to_csv(output / "orders_features.csv", index=False)
    (docs / "data_audit.md").write_text(report, encoding="utf8")
    (docs / "eda_findings.md").write_text(findings, encoding="utf8")
    print(f"{len(orders)} raw orders, {len(clean)} clean orders, {len(tickets)} tickets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date-format", default="%d-%m-%Y")
    args = parser.parse_args()
    try:
        prepare(date_format=args.date_format)
    except FileNotFoundError as error:
        parser.error(f"Missing {error.filename}. Run the supplied generator first.")
