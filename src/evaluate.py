"""Holdout diagnostics. Only the operating threshold uses holdout results."""
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from .prepare import table


def metrics(y, p, threshold=.5):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, precision=precision, recall=recall, F1=f1)


def operating_point(test, y, p):
    costs = pd.DataFrame.from_dict({t: metrics(y, p, t) for t in [.2, .3, .4, .5]}, orient="index")
    costs.index.name = "threshold"
    costs["INR"] = costs.FP * 15 + costs.FN * 120
    threshold = costs.INR.idxmin()
    rows = {}
    for group in ["Metro", "Tier-2"]:
        mask = test["city_tier_" + group].eq(1)
        m = metrics(y[mask], p[mask], threshold)
        rows[group] = dict(orders=mask.sum(), positives=y[mask].sum(),
                           flagged=(p[mask] >= threshold).mean(), recall=m["recall"],
                           precision=m["precision"], FPR=m["FP"] / (m["FP"] + m["TN"]))
    groups = pd.DataFrame(rows).T
    gaps = groups.diff().abs().iloc[1, 2:]
    review = pd.DataFrame({"absolute gap": gaps, "within tolerance": gaps <= .05})
    return threshold, f"""## Operating threshold

{table(costs)}

At INR 15 per false alarm and INR 120 per missed refund, {threshold} is cheapest
among the four options. Selecting it on this holdout makes the cost estimate
optimistic. Validate on fresh orders before operational use.

## City tier review at {threshold}

{table(groups)}

{table(review)}

I use a provisional five percentage point tolerance for each gap. Larger gaps
warrant review. Flag rates measure demographic parity. Recall and false positive
rate (FPR) measure equalized odds, with precision reported separately.
Small positive counts make these differences indicative only. Collect more
Tier-2 examples and test training weights by tier and outcome on validation data
before changing the outreach rule."""


def interpret(models, x, y, test, target):
    prep = models["Logistic"][:-1]
    names = prep.get_feature_names_out()
    z = prep.transform(x)
    zeros = {}
    for penalty, ratio in [("L2", 0), ("L1", 1)]:
        reg = LogisticRegression(solver="liblinear", l1_ratio=ratio, C=1, random_state=42, max_iter=2000)
        reg.fit(z, y)
        zeros[penalty] = names[reg.coef_[0] == 0].tolist()
    forest = models["Forest"]
    rf = forest[-1]
    top = pd.Series(rf.feature_importances_, index=names).nlargest(10)
    perm = permutation_importance(rf, forest[0].transform(test), target, scoring="roc_auc",
                                  n_repeats=5, random_state=42)
    results = pd.DataFrame({"impurity": top, "mean AUC drop": pd.Series(perm.importances_mean, index=names),
                            "SD": pd.Series(perm.importances_std, index=names)}).loc[top.index]
    weak = results.index[results["mean AUC drop"] <= results.SD]
    return f"""## Interpretation

With liblinear and C=1, L2 has {len(zeros['L2'])} exact zeros and L1 has
{len(zeros['L1'])}. L1 removes {', '.join(zeros['L1']) or 'no features'}.

The untuned forest has out-of-bag accuracy {rf.oob_score_:.5f}.
The ten largest impurity importances and their five-repeat holdout permutation
results are shown below for interpretation only.

{table(results)}

Delay measures reflect how far delivery missed its promise. A low restaurant
rating may also indicate quality problems that prompt refund requests.
Features with no clear independent signal (mean AUC drop at most one repeat SD)
are {', '.join(weak) or 'none'}. Correlated predictors can mask each other."""
