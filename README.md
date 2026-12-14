# Swiggy Care Copilot

## Overview

Local Python project for synthetic order refund risk, ticket routing and policy assistance.
The first milestone implements order preparation and report generation. The original
generator is pending. No project dataset, trained models or API are included yet.

## Setup

From the repository root on Linux or macOS run

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## How to reproduce

Run the isolated fixture tests at any time after setup.

    python -W error -m unittest discover -s tests -v

Once the supplied generator is available, place it unchanged at src/generate_data.py.
Run the following from the repository root.

    python src/generate_data.py
    python -m src.prepare

Confirm the generator uses membership_level and YYYY-MM-DD dates.
For timestamps use python -m src.prepare --date-format '%Y-%m-%d %H:%M:%S'.
Check the printed counts against the brief's reference of 4,080 raw orders,
4,000 clean orders and 900 tickets. Inspect policies.md for 12 sections.
These are reference counts only.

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
