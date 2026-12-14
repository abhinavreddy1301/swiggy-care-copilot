# Swiggy Care Copilot

## Overview

Local Python project for synthetic order refund risk, ticket routing and policy assistance.
The supplied generator produced 4,080 orders, 900 tickets (150 per category)
and 12 policies. Removing 80 exact duplicates leaves 4,000 orders for 1,048
customers, including 427 refund requests (10.675%). Raw dates use DD-MM-YYYY.

## Setup

Use Python 3.12 on x86-64 Linux. From the repository root run

    python3 -m venv .venv
    source .venv/bin/activate
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HOME="$PWD/.cache/hf"
    python -m pip install -r requirements.txt

## How to reproduce

Run the tests after setup with the committed artifacts or after rebuilding them.

    python -W error -m unittest discover -s tests -v

To regenerate the committed synthetic data and reports from the root run

    python src/generate_data.py
    python -m src.prepare
    python -m src.train
    python -m src.train_text
    python -m src.eval_rag
    python -m src.eval_agent
    python -m uvicorn app:app --host 127.0.0.1 --port 8000

With the server running, activate the same environment in another terminal and run

    python -m src.benchmark

This replaces docs/api_log.md with live timings. Run one worker. Sessions stay in process memory until restart. GET /health checks the risk model. For POST /predict-risk send the cleaned fields excluding refund_requested. POST /triage takes text and POST /ask takes message and session_id. See docs/api_log.md for JSON examples.

## Repository layout

- src/data.py reads CSVs, audits orders and cleans duplicates and missing values.
- src/features.py derives unscaled features. Near covers 0–3 km, medium covers
  over 3 through 7 km and far covers over 7 km.
- src/prepare.py reads data/raw/{orders.csv,tickets.csv,policies.md}.
  It writes orders_clean.csv and orders_features.csv in data/processed and
  replaces docs/data_audit.md and docs/eda_findings.md. EDA includes raw duplicates.
  Constant columns have undefined Pearson correlations.
- models/ stores fitted classifiers, router labels and the registry. prompts/ contains the quotation template.
- src/rag.py ranks handbook chunks. src/agent.py combines tools with session memory.
- tests/ covers preparation, inference, retrieval, order validation and memory.

## Versions used

Python 3.12.14, NumPy 2.3.5 and pandas 2.2.3.

The modelling step uses scikit-learn 1.8.0 and joblib 1.5.3. It regenerates
customer_segments.csv, orders_model.csv, models/segmenter.pkl and
docs/modelling_report.md, both risk models and models/model_registry.md.
The pinned xgboost-cpu package targets Linux. Run tests after regenerating
artifacts if working from source alone.

## Refund risk

The best untuned model is logistic regression (v1). Tuned XGBoost (v2)
achieved mean five-fold training ROC AUC 0.77687 and test ROC AUC 0.79390.
At threshold 0.20, precision was 38.24%, recall 45.88% and F1 0.41711.
This cutoff minimizes estimated cost among four choices on the same test
set, so confirm the result on new data. Review the city-tier gaps in the
modelling report before using flags for outreach. Never use them to deny
refunds. The model requires completed delivery times and a known customer.

```python
import pandas as pd
from src.predict import predict_one, predict_batch

source = "data/processed/orders_clean.csv"
order = pd.read_csv(source).drop(columns="refund_requested").iloc[0].to_dict()
print(predict_one(order))
probabilities = predict_batch(source, "risk_predictions.csv")
```

Cleaned dates use YYYY-MM-DD. Unknown customer IDs raise ValueError.
Restart prediction processes after training to reload cached models and segments.
After retraining on new data, check RISK_THRESHOLD against the new cost table.

## Ticket routing

The first training or inference run downloads the public sentence-transformers/all-MiniLM-L6-v2
encoder unless cached. For offline use set MINILM_PATH to an existing local
snapshot or put its config, tokenizer files and model.safetensors under
.cache/minilm. The encoder is excluded from Git. Use OMP_NUM_THREADS=2 for
the CPU training configuration used here.

    python -c 'from src.text import classify_ticket; print(classify_ticket("my order has not arrived and it is late"))'

The selected MiniLM network reached 0.98333 macro-F1 versus 0.95005 for
TF-IDF on the same synthetic holdout. See docs/text_report.md for confusion
matrices and mixed complaints. Confidence is the largest class probability
and has not been independently calibrated. The saved models share the label
order in models/router.json. Restart processes after retraining.

## Results summary

| Component | Evaluation | Result |
| --- | --- | --- |
| XGBoost v2 | Training five-fold ROC AUC, mean ± SD | 0.77687 ± 0.03096 |
| XGBoost v2 | Holdout ROC AUC | 0.79390 |
| XGBoost v2 at 0.50 | Precision / recall / F1 | 0.94118 / 0.18824 / 0.31373 |
| XGBoost v2 at 0.20 | Precision / recall / F1 | 0.38235 / 0.45882 / 0.41711 |
| TF-IDF logistic | Test macro-F1 | 0.95005 |
| MiniLM neural network | Test macro-F1 | 0.98333 |
| Policy sections | Hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |
| Fixed slices | Hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |
| Keyword search | Hit@1 / hit@3 | 5/12 (41.67%) / 8/12 (66.67%) |

## Model card

This local demonstration prioritizes completed orders for proactive care,
routes English tickets and quotes handbook sections. All orders, tickets and
policies are synthetic. The scores above describe these generated examples.
The data include repeated customers and ticket templates. The cleaning and
segmentation steps use the full population. Expect performance to change on
new customers, languages or complaint types.

At 0.20 the model flags 102 of 800 holdout orders, including 39 true positives.
It misses 46 refund requests. Under the exercise costs the total is INR 6,465.
Metro orders were flagged 10.88% of the time versus 19.88% for Tier-2.
Recall was 43.28% versus 55.56% and precision 42.03% versus 30.30%.
All three gaps exceed the provisional five percentage point tolerance.
Tier-2 had only 18 positives, so gather more evidence before deployment.

A person must review flagged orders before any rejection. This application
cannot deny a refund or move funds. A wrong top result can yield a confident
quotation of an irrelevant rule, as illustrated in docs/rag_report.md.
Escalate disputed or ambiguous decisions to a human. This unauthenticated
demo returns internal traces and stores messages without expiry. Keep it on
localhost and use synthetic messages only.

## Monitoring and retraining

These are proposed triggers. Check weekly against a frozen training baseline
and confirm data quality before fitting replacements.

| Signal | Trigger for retraining | Response |
| --- | --- | --- |
| Refund prevalence | More than 3 percentage points from 10.675% for two weeks | Refit risk models and select a cutoff on validation data |
| Delay distribution | Median delay shifts by over 10 minutes for two weeks | Refit and compare tier recall on recent labeled orders |
| Ticket mix | Any queue shifts over 10 percentage points from one sixth for two weeks | Label recent tickets and retrain both routers |
| Handbook changes | Any revised section | Rebuild the index and rerun retrieval and compensation checks |

## Versioning

Git tracks code, prompts, reports, pins, tests and the small synthetic files
and fitted artifacts required here. For larger runs, track immutable dataset
snapshots, encoder weights, vector stores and trained binaries with DVC,
committing their hashes and manifests to Git. The same seed on changed rows
can yield different splits, centroids and weights. Retain input hashes, encoder
revision, library versions, feature schema and threshold with each release.
The external MiniLM checkpoint is cached separately, so a changed upstream
revision can affect future reproduction.

## Responsible AI checklist

| Item | Status | Evidence or remaining work |
| --- | --- | --- |
| Data representativeness | Not met | Synthetic templates cannot establish real-world coverage |
| Missing data and outliers handled | Met | docs/data_audit.md explains median fills and preserved outliers |
| Bias evaluated on all groups | Not met | docs/modelling_report.md covers the two city tiers only |
| Stability under cross-validation | Met | docs/modelling_report.md gives fold means, variation and train gaps for risk models |
| Explainability | Met | docs/modelling_report.md gives permutation checks and docs/agent_report.md demonstrates citations |
| Privacy | Not met | Session isolation is tested but authentication, expiry and redaction are absent |
| Human oversight for high-risk decisions | Met | Model card and P12 require review. The tools are read-only |
| Continuous monitoring | Not met | The triggers above have no automated monitoring service |
