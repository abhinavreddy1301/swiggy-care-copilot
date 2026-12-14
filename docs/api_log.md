# Local API checks

Start a single worker with

    python -m uvicorn app:app --host 127.0.0.1 --port 8000

Run python -m src.benchmark from another shell. Timings include localhost HTTP and JSON decoding. The first text call includes model startup.

GET /health returned 200 in 12.710 ms. `{"status": "ok", "model_version": "v2"}`

## POST /predict-risk — HTTP 200 in 33.449 ms

Request

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response

```json
{
  "probability": 0.2551265060901642,
  "threshold": 0.2,
  "flagged": true
}
```

## POST /predict-risk — HTTP 200 in 13.369 ms

Request

```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```

Response

```json
{
  "probability": 0.039856161922216415,
  "threshold": 0.2,
  "flagged": false
}
```

## POST /predict-risk — HTTP 422 in 1.709 ms

Request

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response

```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {
        "gt": 0
      }
    }
  ]
}
```

## POST /triage — HTTP 200 in 3300.063 ms

Request

```json
{
  "text": "The food is cold"
}
```

Response

```json
{
  "category": "food_quality",
  "confidence": 0.9915900826454163
}
```

## POST /triage — HTTP 200 in 18.679 ms

Request

```json
{
  "text": "Payment failed but I was charged"
}
```

Response

```json
{
  "category": "payment_failure",
  "confidence": 0.9988062381744385
}
```

## POST /triage — HTTP 422 in 2.011 ms

Request

```json
{
  "text": "  "
}
```

Response

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "  ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## POST /ask — HTTP 200 in 68.487 ms

Request

```json
{
  "message": "My order ORD000266 was late",
  "session_id": "demo"
}
```

Response

```json
{
  "answer": "ORD000266 arrived 104 minutes late. Delay credit is INR 100. [P01]",
  "trace": [
    {
      "thought": "Verify the order before further checks.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply the P01 delay bands.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "amount_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Flag orders for internal review.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "probability": 0.8088660836219788,
        "flagged": true
      }
    }
  ]
}
```

## POST /ask — HTTP 200 in 54.121 ms

Request

```json
{
  "message": "Will I get compensation?",
  "session_id": "demo"
}
```

Response

```json
{
  "answer": "ORD000266 arrived 104 minutes late. Delay credit is INR 100. [P01]",
  "trace": [
    {
      "thought": "Verify the order before further checks.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply the P01 delay bands.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "amount_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Flag orders for internal review.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "probability": 0.8088660836219788,
        "flagged": true
      }
    }
  ]
}
```

## POST /ask — HTTP 422 in 1.855 ms

Request

```json
{
  "message": "",
  "session_id": "demo"
}
```

Response

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Warm in-process benchmark

| Mode | Orders | Total ms | Mean ms per order |
| --- | --- | --- | --- |
| Single | 100 | 918.535 | 9.18535 |
| CSV batch | 4000 | 120.021 | 0.03001 |

Maximum absolute probability difference on the first 100 orders was 0
using the original in-memory arrays. Batch timing includes file input and output.

Use single scoring when an agent needs an immediate answer about one completed delivery.  
Use the batch path for a nightly outreach queue because it amortizes feature preparation.  
Both paths require actual delivery times, so neither predicts an order still in transit.
