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

## Stratified split

| refund_requested | train | test |
| --- | --- | --- |
| 0 | 2858 | 715 |
| 1 | 342 | 85 |

Always predicting no refund achieves 89.375% accuracy.
Most orders have no refund. This rule misses every positive case.

## Model comparison

The confusion counts, precision, recall, F1 and AUC use the holdout at
cutoff 0.5 (AUC uses continuous probabilities). Train and CV are ROC AUC.
Five stratified training folds use fold-specific encoders and logistic scaling.
ROC AUC measures ranking across cutoffs despite the class imbalance.
I flag a train minus CV gap above 0.05 as suggestive of overfitting.

| index | TN | FP | FN | TP | precision | recall | F1 | AUC | train | CV | SD | gap | overfit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 713 | 2 | 66 | 19 | 0.90476 | 0.22353 | 0.35849 | 0.78415 | 0.79171 | 0.75768 | 0.02307 | 0.03403 | limited evidence |
| Forest | 714 | 1 | 68 | 17 | 0.94444 | 0.2 | 0.3301 | 0.74138 | 1.0 | 0.73096 | 0.00962 | 0.26904 | likely |
| XGBoost | 707 | 8 | 65 | 20 | 0.71429 | 0.23529 | 0.35398 | 0.70136 | 1.0 | 0.70072 | 0.01664 | 0.29928 | likely |
| Tuned forest | 715 | 0 | 70 | 15 | 1.0 | 0.17647 | 0.3 | 0.77068 | 0.9108 | 0.75804 | 0.01995 | 0.15275 | likely |
| Tuned XGBoost | 714 | 1 | 69 | 16 | 0.94118 | 0.18824 | 0.31373 | 0.7939 | 0.81945 | 0.77687 | 0.03096 | 0.04259 | limited evidence |

Tuned forest evaluated 9 combinations. Best parameters were `{'randomforestclassifier__max_depth': 10, 'randomforestclassifier__min_samples_leaf': 15}`.

Tuned XGBoost evaluated 10 combinations. Best parameters were `{'xgbclassifier__n_estimators': 60, 'xgbclassifier__max_depth': 2, 'xgbclassifier__learning_rate': 0.08}`.

The forest used grid search and XGBoost used randomized search.
Mean training CV AUC selected Logistic for v1 and Tuned XGBoost for v2 before holdout evaluation.

## Operating threshold

| threshold | TN | FP | FN | TP | precision | recall | F1 | INR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 652 | 63 | 46 | 39 | 0.38235 | 0.45882 | 0.41711 | 6465 |
| 0.3 | 696 | 19 | 59 | 26 | 0.57778 | 0.30588 | 0.4 | 7365 |
| 0.4 | 711 | 4 | 64 | 21 | 0.84 | 0.24706 | 0.38182 | 7740 |
| 0.5 | 714 | 1 | 69 | 16 | 0.94118 | 0.18824 | 0.31373 | 8295 |

At INR 15 per false alarm and INR 120 per missed refund, 0.2 is cheapest
among the four options. Selecting it on this holdout makes the cost estimate
optimistic. Validate on fresh orders before operational use.

## City tier review at 0.2

| index | orders | positives | flagged | recall | precision | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Metro | 634.0 | 67.0 | 0.10883 | 0.43284 | 0.42029 | 0.07055 |
| Tier-2 | 166.0 | 18.0 | 0.1988 | 0.55556 | 0.30303 | 0.15541 |

| index | absolute gap | within tolerance |
| --- | --- | --- |
| flagged | 0.08996 | False |
| recall | 0.12272 | False |
| precision | 0.11726 | False |
| FPR | 0.08486 | False |

I use a provisional five percentage point tolerance for each gap. Larger gaps
warrant review. Flag rates measure demographic parity. Recall and false positive
rate (FPR) measure equalized odds, with precision reported separately.
Small positive counts make these differences indicative only. Collect more
Tier-2 examples and test training weights by tier and outcome on validation data
before changing the outreach rule.

## Interpretation

With liblinear and C=1, L2 has 0 exact zeros and L1 has
14. L1 removes segment_Frequent customers, segment_Large baskets, city_Bengaluru, city_Chennai, city_Delhi, city_Jaipur, distance_band_near, promised_eta_min, actual_delivery_min, delay_ratio, value_per_item, cuisine_category_North Indian, payment_mode_Cash on Delivery, payment_mode_Wallet.

The untuned forest has out-of-bag accuracy 0.90250.
The ten largest impurity importances and their five-repeat holdout permutation
results are shown below for interpretation only.

| index | impurity | mean AUC drop | SD |
| --- | --- | --- | --- |
| delay_min | 0.11164 | 0.02695 | 0.01263 |
| delay_ratio | 0.09999 | 0.02561 | 0.01199 |
| actual_delivery_min | 0.0804 | 0.00452 | 0.01063 |
| order_value_inr | 0.05215 | 0.00505 | 0.00338 |
| value_per_item | 0.05014 | 0.00522 | 0.00635 |
| restaurant_rating | 0.04927 | 0.02634 | 0.00839 |
| delivery_distance_km | 0.04904 | -0.00774 | 0.0091 |
| avg_order_value_inr | 0.04877 | -0.00381 | 0.00815 |
| customer_age | 0.04489 | 0.00542 | 0.0055 |
| customer_tenure_days | 0.04473 | 0.00128 | 0.0031 |

Delay measures reflect how far delivery missed its promise. A low restaurant
rating may also indicate quality problems that prompt refund requests.
Features with no clear independent signal (mean AUC drop at most one repeat SD)
are actual_delivery_min, value_per_item, delivery_distance_km, avg_order_value_inr, customer_age, customer_tenure_days. Correlated predictors can mask each other.
