# Data audit

Raw orders shape (4080, 21). Exact duplicates 80.
Clean orders 4000. Tickets 900.

| index | dtype | missing |
| --- | --- | --- |
| order_id | object | 0 |
| customer_id | object | 0 |
| order_date | object | 0 |
| order_hour | int64 | 0 |
| city | object | 0 |
| city_tier | object | 0 |
| cuisine_category | object | 0 |
| membership_level | object | 0 |
| payment_mode | object | 0 |
| weather | object | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## Numeric summary

| index | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080.0 | 17.28333 | 3.78039 | 10.0 | 14.0 | 18.0 | 20.0 | 23.0 |
| items_count | 4080.0 | 3.58922 | 1.58362 | 1.0 | 2.0 | 3.0 | 5.0 | 9.0 |
| order_value_inr | 4080.0 | 397.34387 | 370.39971 | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 |
| delivery_distance_km | 4080.0 | 4.13203 | 2.36874 | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 |
| promised_eta_min | 4080.0 | 36.51225 | 9.91718 | 15.0 | 29.0 | 35.0 | 42.0 | 80.0 |
| actual_delivery_min | 4080.0 | 50.95833 | 18.83966 | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 |
| restaurant_rating | 3911.0 | 4.08405 | 0.49188 | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 |
| customer_age | 3885.0 | 40.79768 | 13.88869 | 18.0 | 28.0 | 41.0 | 53.0 | 65.0 |
| customer_tenure_days | 4080.0 | 557.57353 | 293.42154 | 3.0 | 417.75 | 588.0 | 755.0 | 1309.0 |
| orders_last_90d | 4080.0 | 10.91299 | 5.77506 | 1.0 | 5.0 | 13.0 | 15.0 | 22.0 |
| avg_order_value_inr | 4080.0 | 370.72034 | 184.17425 | 156.0 | 262.0 | 298.5 | 355.0 | 963.0 |
| refund_requested | 4080.0 | 0.10686 | 0.30898 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |

## Cleaning decisions

After removing exact duplicates, medians resist extremes in restaurant ratings
(4.1) and customer ages (41).
We retain 410 orders outside the 1.5 × IQR fences.
Unusual INR amounts may represent legitimate orders relevant to refund risk.

Distance bands in km are [0, 3], (3, 7] and (7, infinity).
Alphabetical encoding would rank Gold below Silver. The explicit codes Basic 0,
Silver 1 and Gold 2 preserve the actual progression of benefits.

The brief uses all rows for cleaning and planned segmentation. This simplification
can leak test distribution information. In production fit these statistics and
scalers on training rows only. No scaling occurs here.
