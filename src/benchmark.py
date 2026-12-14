"""Record actual localhost responses and in-process risk timings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .predict import predict_one, predict_batch, ROOT


def request(path, data=None):
    url = "http://127.0.0.1:8000" + path
    payload = json.dumps(data).encode() if data is not None else None
    req = Request(url, payload, headers={"Content-Type": "application/json"})
    start = perf_counter()
    try:
        response = urlopen(req, timeout=90)
    except HTTPError as exc:
        response = exc
    with response:
        body = json.load(response)
    return response.status, body, (perf_counter()-start)*1000


def benchmark():
    path = ROOT / "data/processed/orders_clean.csv"
    orders = pd.read_csv(path).drop(columns="refund_requested")
    records = orders.head(100).to_dict("records")
    cases = {
        "/predict-risk": [records[0], records[1], dict(records[0], items_count=0)],
        "/triage": [{"text": t} for t in ["The food is cold", "Payment failed but I was charged", "  "]],
        "/ask": [dict(message=m, session_id="demo") for m in
                 ["My order ORD000266 was late", "Will I get compensation?", ""]],
    }
    log = ["# Local API checks", "Start a single worker with",
           "    python -m uvicorn app:app --host 127.0.0.1 --port 8000",
           "Run python -m src.benchmark from another shell. Timings include localhost HTTP and JSON decoding. The first text call includes model startup."]
    status, health, ms = request("/health")
    assert status == 200 and health["model_version"] == "v2"
    log.append(f"GET /health returned {status} in {ms:.3f} ms. `{json.dumps(health)}`")
    for endpoint, payloads in cases.items():
        for data, expected in zip(payloads, [200, 200, 422]):
            status, body, ms = request(endpoint, data)
            assert status == expected, (endpoint, body)
            if endpoint == "/ask" and status == 200:
                assert "INR 100" in body["answer"]
            log.append(f"## POST {endpoint} — HTTP {status} in {ms:.3f} ms")
            for label, obj in [("Request", data), ("Response", body)]:
                log.append(label + "\n\n```json\n" + json.dumps(obj, indent=2) + "\n```")
    predict_one(records[0])
    start = perf_counter()
    singles = [predict_one(r) for r in records]
    one = (perf_counter()-start)*1000
    with TemporaryDirectory() as tmp:
        start = perf_counter()
        batch = predict_batch(path, Path(tmp)/"predictions.csv")
        total = (perf_counter()-start)*1000
    delta = np.max(np.abs(batch[:100] - singles))
    assert delta <= 1e-9
    log.append(f"""## Warm in-process benchmark

| Mode | Orders | Total ms | Mean ms per order |
| --- | --- | --- | --- |
| Single | 100 | {one:.3f} | {one/100:.5f} |
| CSV batch | {len(batch)} | {total:.3f} | {total/len(batch):.5f} |

Maximum absolute probability difference on the first 100 orders was {delta:.3g}
using the original in-memory arrays. Batch timing includes file input and output.

Use single scoring when an agent needs an immediate answer about one completed delivery.  
Use the batch path for a nightly outreach queue because it amortizes feature preparation.  
Both paths require actual delivery times, so neither predicts an order still in transit.""")
    (ROOT / "docs/api_log.md").write_text("\n\n".join(log)+"\n")
    print(log[-1])


if __name__ == "__main__":
    benchmark()
