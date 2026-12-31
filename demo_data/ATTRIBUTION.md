# Demo Data Attribution & License

The two compact Parquet files in this directory (`alerts_top100_with_shap.parquet` and `alert_edges_sample.parquet`, ~1.04 MB total) are **derived, pre-scored subsets** created solely for the non-commercial Mule-Hunter educational/portfolio demo.

- **Source dataset:** Anti Money Laundering Transaction Data (**SAML-D**), Kaggle (`berkanoztas/synthetic-transaction-monitoring-dataset-aml`), by Berkan Öztas.
- **Data type:** **Synthetic** (computer-generated). Contains NO real bank accounts, customers, or transactions.
- **License:** **CC BY-NC-SA 4.0** (Attribution – NonCommercial – ShareAlike 4.0 International).
- **What these files contain:** Top 100 daily scored `(account, day)` alerts from the 48-day test window (`2023-07-07` → `2023-08-23`, 4,800 rows) with precomputed SHAP reasons, plus capped 1-hop local subgraph edges (10,290 rows) for the NetworkX Money Map.
- **Not included:** The full 9.5M-row raw `SAML-D.csv` is excluded from this repository.
