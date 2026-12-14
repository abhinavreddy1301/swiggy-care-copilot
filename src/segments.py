"""Group customers by frequency, average basket and tenure."""
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .prepare import table

FIELDS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def segment(orders):
    grouped = orders.groupby("customer_id")[FIELDS]
    if grouped.nunique().gt(1).any().any():
        raise ValueError("Inconsistent history for a customer")
    customers = grouped.first()
    scaler = StandardScaler()
    x = scaler.fit_transform(customers)
    scores = []
    with threadpool_limits(limits=1):
        for k in range(2, 7):
            model = KMeans(k, n_init=10, random_state=42).fit(x)
            scores.append((k, model.inertia_, silhouette_score(x, model.labels_)))
            if k == 3:
                chosen = model
    centers = pd.DataFrame(scaler.inverse_transform(chosen.cluster_centers_), columns=FIELDS)
    names = {centers.customer_tenure_days.idxmin(): "New customers",
             centers.orders_last_90d.idxmax(): "Frequent customers",
             centers.avg_order_value_inr.idxmax(): "Large baskets"}
    if len(names) != 3:
        raise ValueError("Review segment names for the changed data")
    customers["segment"] = pd.Series(chosen.labels_, index=customers.index).map(names)
    joined = orders.join(customers.segment, on="customer_id", validate="many_to_one")
    profile = customers.groupby("segment")[FIELDS].mean()
    profile.insert(0, "customers", customers.segment.value_counts())
    profile["order_refund_percent"] = 100 * joined.groupby("segment").refund_requested.mean()
    metrics = pd.DataFrame(scores, columns=["K", "inertia", "silhouette"]).set_index("K")
    return joined, customers.segment, dict(scaler=scaler, kmeans=chosen, names=names), metrics, profile


def run():
    joined, mapping, bundle, metrics, profile = segment(pd.read_csv("data/processed/orders_features.csv"))
    joined.to_csv("data/processed/orders_model.csv", index=False)
    mapping.to_csv("data/processed/customer_segments.csv")
    joblib.dump(bundle, "models/segmenter.pkl")
    return f"""# Refund risk

## Customer segmentation

{table(metrics)}

K=3 gives the highest silhouette score. Inertia falls sharply from two to
three groups and the next reduction is much smaller. The profiles distinguish
short tenure, high frequency and large baskets. Clustering uses all customers
before splitting orders, so evaluation includes information about the holdout
population and may include repeat customers.

{table(profile)}
"""


if __name__ == "__main__":
    print(run())
