# Raw orders

## Distribution and 1.5 × IQR outliers

| index | min | 25% | 50% | 75% | max | outliers | skew |
| --- | --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 | 421 | 12.34201 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 106 | 1.05935 |
| actual_delivery_min | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 | 108 | 2.62939 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 | 13 | -0.13854 |

order_value_inr has the largest absolute sample skewness (12.342).

## Pearson correlation with refund_requested

| index | r |
| --- | --- |
| refund_requested | 1.0 |
| actual_delivery_min | 0.33432 |
| restaurant_rating | -0.12036 |
| order_hour | 0.07692 |
| items_count | 0.05116 |
| orders_last_90d | -0.03367 |
| avg_order_value_inr | 0.03337 |
| delivery_distance_km | 0.01971 |
| promised_eta_min | 0.01701 |
| customer_tenure_days | -0.01539 |
| customer_age | -0.00618 |
| order_value_inr | 0.00041 |

## Refund rate by city_tier

| city_tier | size | refund_percent |
| --- | --- | --- |
| Metro | 3242 | 10.05552 |
| Tier-2 | 838 | 13.12649 |

## Refund rate by payment_mode

| payment_mode | size | refund_percent |
| --- | --- | --- |
| Card | 758 | 10.94987 |
| Cash on Delivery | 696 | 12.06897 |
| UPI | 2208 | 10.00906 |
| Wallet | 418 | 11.48325 |

## Refund rate by weather

| weather | size | refund_percent |
| --- | --- | --- |
| Clear | 3299 | 9.79085 |
| Rain | 781 | 14.46863 |