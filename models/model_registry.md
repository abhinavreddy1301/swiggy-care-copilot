# Test results at cutoff 0.5

| file | data | model | date | parameters | AUC | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| models/model_v1.pkl | data/processed/orders_model.csv | Logistic | 2026-12-14 | C=1.0, solver=lbfgs | 0.78415 | 0.35849 |
| models/model_v2.pkl | data/processed/orders_model.csv | Tuned XGBoost | 2026-12-14 | max_depth=2, learning_rate=0.08, n_estimators=60 | 0.7939 | 0.31373 |
