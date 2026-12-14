# Swiggy Care Copilot

## Overview

Local Python project for synthetic order refund risk, ticket routing and policy assistance.
The supplied generator produced 4,080 orders, 900 tickets (150 per category)
and 12 policies. Removing 80 exact duplicates leaves 4,000 orders for 1,048
customers, including 427 refund requests (10.675%). Raw dates use DD-MM-YYYY.

## Setup

From the repository root on Linux or macOS run

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## How to reproduce

Run the tests after setup with the committed artifacts or after rebuilding them.

    python -W error -m unittest discover -s tests -v

To regenerate the committed synthetic data and reports from the root run

    python src/generate_data.py
    python -m src.prepare
    python -m src.train
    python -m src.train_text

## Repository layout

- src/data.py reads CSVs, audits orders and cleans duplicates and missing values.
- src/features.py derives unscaled features. Near covers 0–3 km, medium covers
  over 3 through 7 km and far covers over 7 km.
- src/prepare.py reads data/raw/{orders.csv,tickets.csv,policies.md}.
  It writes orders_clean.csv and orders_features.csv in data/processed and
  replaces docs/data_audit.md and docs/eda_findings.md. EDA includes raw duplicates.
  Constant columns have undefined Pearson correlations.
- tests/ uses temporary files. models/ and prompts/ are reserved for later stages.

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
