"""Train, select and version refund-risk models."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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


def fit_candidates(train, y):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from xgboost import XGBClassifier

    encoder = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), ["segment", "city", "distance_band"])
    ], remainder="passthrough", verbose_feature_names_out=False)
    candidates = {
        "Logistic": make_pipeline(encoder, StandardScaler(), LogisticRegression(random_state=42, max_iter=1000)),
        "Forest": make_pipeline(encoder, RandomForestClassifier(random_state=42, oob_score=True, n_estimators=80)),
        "XGBoost": make_pipeline(encoder, XGBClassifier(random_state=42, n_jobs=1)),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    options = dict(cv=folds, scoring="roc_auc", error_score="raise")
    scores = {}
    for name, model in candidates.items():
        scores[name] = cross_val_score(model, train, y, **options)
        model.fit(train, y)
    searches = {
        "Tuned forest": GridSearchCV(candidates["Forest"], {
            "randomforestclassifier__max_depth": [5, 10, None],
            "randomforestclassifier__min_samples_leaf": [1, 5, 15]}, **options),
        "Tuned XGBoost": RandomizedSearchCV(candidates["XGBoost"], {
            "xgbclassifier__max_depth": [2, 3, 5],
            "xgbclassifier__learning_rate": [.03, .08, .15],
            "xgbclassifier__n_estimators": [60, 100, 150]},
            n_iter=10, random_state=42, **options),
    }
    details = []
    for name, search in searches.items():
        search.fit(train, y)
        candidates[name] = search.best_estimator_
        scores[name] = pd.Series([search.cv_results_[f"split{i}_test_score"][search.best_index_]
                                  for i in range(5)]).to_numpy()
        details.append(f"{name} evaluated {len(search.cv_results_['params'])} combinations. "
                       f"Best parameters were `{search.best_params_}`.")
    return candidates, scores, details
def run(fits=None):
    import joblib
    from datetime import date
    from .evaluate import interpret, metrics, operating_point

    intro = segments.run()
    data = "data/processed/orders_model.csv"
    x, test, y, target = split(pd.read_csv(data))
    models, scores, details = fits or fit_candidates(x, y)
    means = {name: s.mean() for name, s in scores.items()}
    first = max((n for n in means if not n.startswith("Tuned")), key=means.get)
    best = max(means, key=means.get)
    rows = {}
    for name, model in models.items():
        prob = model.predict_proba(test)[:, 1]
        train_auc = roc_auc_score(y, model.predict_proba(x)[:, 1])
        gap = train_auc - means[name]
        rows[name] = dict(**metrics(target, prob), AUC=roc_auc_score(target, prob),
                          train=train_auc, CV=means[name], SD=scores[name].std(),
                          gap=gap, overfit="likely" if gap > .05 else "limited evidence")
    threshold, audit = operating_point(test, target, models[best].predict_proba(test)[:, 1])
    registry = []
    for version, name in [("v1", first), ("v2", best)]:
        path = f"models/model_{version}.pkl"
        joblib.dump(models[name], path, compress=3)
        params = models[name][-1].get_params()
        keys = ["C", "solver", "max_depth", "learning_rate", "n_estimators", "min_samples_leaf"]
        registry.append(dict(file=path, data=data, model=name, date=date.today(),
                             parameters=", ".join(f"{k}={params[k]}" for k in keys if k in params),
                             AUC=rows[name]["AUC"], F1=rows[name]["F1"]))
    Path("models/model_registry.md").write_text("# Test results at cutoff 0.5\n\n" +
                                                table(pd.DataFrame(registry).set_index("file")) + "\n")
    counts = pd.DataFrame({"train": y.value_counts(), "test": target.value_counts()})
    report = f"""{intro}
## Stratified split

{table(counts)}

Always predicting no refund achieves {1-target.mean():.3%} accuracy.
Most orders have no refund. This rule misses every positive case.

## Model comparison

The confusion counts, precision, recall, F1 and AUC use the holdout at
cutoff 0.5 (AUC uses continuous probabilities). Train and CV are ROC AUC.
Five stratified training folds use fold-specific encoders and logistic scaling.
ROC AUC measures ranking across cutoffs despite the class imbalance.
I flag a train minus CV gap above 0.05 as suggestive of overfitting.

{table(pd.DataFrame(rows).T.infer_objects())}

{details[0]}

{details[1]}

The forest used grid search and XGBoost used randomized search.
Mean training CV AUC selected {first} for v1 and {best} for v2 before holdout evaluation.

{audit}

{interpret(models, x, y, test, target)}
"""
    Path("docs/modelling_report.md").write_text(report)
    print(report)
    return threshold


if __name__ == "__main__":
    run()
