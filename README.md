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

Run the isolated fixture tests at any time after setup.

    python -W error -m unittest discover -s tests -v

To regenerate the committed synthetic data and reports from the root run

    python src/generate_data.py
    python -m src.prepare
    python -m src.train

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
docs/modelling_report.md. The logistic regression is an evaluation baseline.
Ensemble comparison, model selection and serving are pending.
