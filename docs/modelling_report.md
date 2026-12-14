# Refund risk

## Customer segmentation

| K | inertia | silhouette |
| --- | --- | --- |
| 2 | 1473.63382 | 0.53369 |
| 3 | 465.90615 | 0.70005 |
| 4 | 362.44799 | 0.58247 |
| 5 | 305.23305 | 0.57765 |
| 6 | 260.35047 | 0.49186 |

K=3 gives the highest silhouette score. Inertia falls sharply from two to
three groups and the next reduction is much smaller. The profiles distinguish
short tenure, high frequency and large baskets. Clustering uses all customers
before splitting orders, so evaluation includes information about the holdout
population and may include repeat customers.

| segment | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | order_refund_percent |
| --- | --- | --- | --- | --- | --- |
| Frequent customers | 412 | 14.00485 | 278.58495 | 704.57282 | 9.90403 |
| Large baskets | 270 | 5.12222 | 740.0037 | 510.99259 | 12.77778 |
| New customers | 366 | 2.22131 | 325.94809 | 60.98634 | 11.40741 |

## Stratified split and logistic baseline

| refund_requested | train | test |
| --- | --- | --- |
| 0 | 2858 | 715 |
| 1 | 342 | 85 |

Always predicting no refund gives 89.375% accuracy on the holdout.
The majority class dominates accuracy. This rule misses every requested refund.

The encoder and scaler fit within each training fold. The model uses completed
delivery times, so it applies after delivery. At a probability cutoff of 0.5
the test results are

| index | predicted 0 | predicted 1 |
| --- | --- | --- |
| actual 0 | 713 | 2 |
| actual 1 | 66 | 19 |

| Precision | Recall | F1 | ROC AUC | Train AUC | Five-fold AUC mean | AUC SD | Train minus CV |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.90476 | 0.22353 | 0.35849 | 0.78415 | 0.79171 | 0.75768 | 0.02307 | 0.03403 |
