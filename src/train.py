"""Rebuild segmentation and evaluate the first refund-risk baseline."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import segments
from .prepare import table


def split(orders):
    y = orders.refund_requested
    x = orders.drop(columns=["order_id", "customer_id", "refund_requested",
                             "order_date", "membership_level"])
    return train_test_split(x, y, test_size=.2, random_state=42, stratify=y)


def baseline(orders):
    train, test, y, target = split(orders)
    encoder = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), ["segment", "city", "distance_band"])
    ], remainder="passthrough")
    model = make_pipeline(encoder, StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = cross_val_score(model, train, y, cv=folds, scoring="roc_auc")
    model.fit(train, y)
    training_auc = roc_auc_score(y, model.predict_proba(train)[:, 1])
    pred = model.predict(test)
    auc = roc_auc_score(target, model.predict_proba(test)[:, 1])
    precision, recall, f1, _ = precision_recall_fscore_support(target, pred, average="binary")
    counts = pd.DataFrame({"train": y.value_counts(), "test": target.value_counts()}).sort_index()
    matrix = pd.DataFrame(confusion_matrix(target, pred), index=["actual 0", "actual 1"],
                          columns=["predicted 0", "predicted 1"])
    return f"""
## Stratified split and logistic baseline

{table(counts)}

Always predicting no refund gives {1-target.mean():.3%} accuracy on the holdout.
The majority class dominates accuracy. This rule misses every requested refund.

The encoder and scaler fit within each training fold. The model uses completed
delivery times, so it applies after delivery. At a probability cutoff of 0.5
the test results are

{table(matrix)}

| Precision | Recall | F1 | ROC AUC | Train AUC | Five-fold AUC mean | AUC SD | Train minus CV |
| --- | --- | --- | --- | --- | --- | --- | --- |
| {precision:.5f} | {recall:.5f} | {f1:.5f} | {auc:.5f} | {training_auc:.5f} | {scores.mean():.5f} | {scores.std():.5f} | {training_auc-scores.mean():.5f} |
"""


if __name__ == "__main__":
    report = segments.run() + baseline(pd.read_csv("data/processed/orders_model.csv"))
    Path("docs/modelling_report.md").write_text(report, encoding="utf8")
    print(report)
