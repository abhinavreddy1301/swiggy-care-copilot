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

