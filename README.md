# 🛡️ Mule-Hunter

> **Synthetic Data Notice:** This project uses **SAML-D** (`berkanoztas/synthetic-transaction-monitoring-dataset-aml`, **CC BY-NC-SA 4.0**), a **synthetic (computer-generated)** dataset — NOT real bank data. Results on synthetic data do **not** prove performance inside a real bank. **Never upload real customer data to the demo.**

Mule-Hunter ranks bank accounts that behave like **money mules** (accounts used to receive and quickly pass on dirty money), shows **plain-English SHAP reasons** for every flagged alert, visualizes local money flows with **NetworkX**, and records investigator feedback in **SQLite**.

---

## Key Rules & Design Choices

1. **Whole-day chronological split (70 / 15 / 15):**
   - `TRAIN`: `2022-10-07` → `2023-05-19` (225 days, 6,690,227 tx, 12,498 / 5,726,357 positive account-days)
   - `VAL`: `2023-05-20` → `2023-07-06` (48 days, 1,429,816 tx, 2,604 / 1,240,419 positive account-days)
   - `TEST` *(locked until final evaluation)*: `2023-07-07` → `2023-08-23` (48 days, 1,384,809 tx, 2,992 / 1,208,323 positive account-days)
2. **Alert unit:** One `(account, day)` pair. Positive if that account appears as sender or receiver on a suspicious transaction that day.
3. **Strictly past-only features (62 features):** Verified by both a unit future-perturbation test and a real-data recompute check on Day 225 (`2023-05-20`, max float32 diff `0.000488`).
4. **No label or typology leakage:** `Is_laundering`, `Laundering_type`, `account`, and `day_idx` are explicitly blocked from model inputs.
5. **Training-only weighting/resampling:** Validation and test stay unweighted at true real-world prevalence (~0.21–0.25%).
6. **16 GB laptop friendly:** Chunked CSV → `zstd` Parquet (`950.02 MB → 137.84 MB`, **85.5% smaller**, peak RAM **487 MB** during conversion).
7. **Risk score (0–100):** A **ranking score**, not a proven chance of crime. Human investigators make the final call.

---

## Real Results (Untouched TEST Set: `2023-07-07` → `2023-08-23`)

We **never** rely on accuracy — flagging nothing would still be ~99.8% accurate!

| System | PR-AUC | Lift vs Random (`0.002476`) | Daily R@50 (FA/catch) | Daily R@100 (FA/catch) | Daily R@500 (FA/catch) |
|---|---:|---:|---:|---:|---:|
| Binary Mule Rule (yes/no) | — | — | `0.0241` (`107.31` overall) | — | — |
| Flow-only Rule | `0.003752` | `1.52×` | `0.0075` (`99.0`) | `0.0183` (`87.89`) | `0.0662` (`125.98`) |
| Combined Rule | `0.008964` | `3.62×` | `0.0288` (`26.91`) | `0.0408` (`39.34`) | `0.1032` (`82.33`) |
| **LightGBM (`lgb_unweighted`)** | **`0.876007`** | **`353.78×`** | **`0.7052` (`0.18`)** | **`0.9026` (`0.79`)** | **`0.9754` (`7.24`)** |
| LightGBM (excl. partial last day) | `0.876671` | `352.87×` | `0.6989` (`0.16`) | `0.9006` (`0.76`) | `0.9748` (`7.11`) |

- **Leakage sanity check (VAL):** Accounts *never* suspicious in train scored PR-AUC **`0.9198`**, and completely brand-new accounts scored **`0.9577`**.
- **Held-out suspicious typology (`Scatter-Gather`):** Removed `443` train + `82` val positive account-days. Overall test PR-AUC stayed `0.8706`. On `Scatter-Gather` (`n=72`): Recall@100 shifted **`84.7% → 83.3%`** and median risk score dropped **`61.6 → 48.5`** (−13.1 pts).
- **SHAP explainability:** Exact `shap.TreeExplainer` on top 100 daily test alerts (`4,800` alerts, max additivity error `3e-06`), translated into plain-English top 3 warning signs + top 2 calming factors.
- **Drift checks (PSI) & delayed-label monthly retraining (28-day delay):**
  - Score drift (`VAL → TEST`): PSI = **`0.01488`** (**stable**)
  - Lifetime cumulative features (`past_in_tx_cum`: PSI **`1.024`**, `past_out_tx_cum`: PSI **`0.420`**) showed **major drift** because cumulative counts grow forever — while fixed-window features (`sum_unique_receivers_7d`: PSI `0.0013`, `active_days_30d`: PSI `0.0062`) stayed rock-solid stable.
  - By Month 3 (`Jul–Aug`), **monthly retraining with 28-day delayed labels** scored PR-AUC **`0.8781`** (`R@100=0.903`) vs **`0.8482`** (`R@100=0.876`) for the frozen model (**+0.0299 PR-AUC**).

Charts and JSON reports live in [`reports/`](reports/).

---

## Folder Layout

```text
Mule-Hunter/
├── index.html                   # Existing landing page (updated with real results)
├── app/
│   └── streamlit_app.py         # 4-view dashboard (Alert List, Account, Money Map, Results)
├── demo_data/                   # Tiny 1.04 MB pre-scored bundle for online demo + ATTRIBUTION.md
├── src/
│   ├── config.py                # Paths, verified SAML-D schema, forbidden inputs
│   ├── data_loader.py           # Chunked CSV -> zstd Parquet converter
│   ├── eda.py                   # Phase 1 exploratory data analysis & charts
│   ├── splits.py                # Frozen chronological 70/15/15 whole-day split
│   ├── metrics.py               # PR-AUC, daily Recall@K, false alarms per true catch
│   ├── rule_baseline.py         # Simple past-only binary & heuristic rule baselines
│   ├── features.py              # 62 strictly past-only fan-in/out, speed, burst & layering features
│   ├── train.py                 # LightGBM experiments (train-only weighting/resampling)
│   ├── evaluate.py              # Untouched TEST evaluation, typology breakdown & holdout test
│   ├── explainer.py             # TreeSHAP -> plain-English reasons + compact Money Map edges
│   ├── graph_view.py            # Small NetworkX ego-network renderer
│   ├── feedback_store.py        # SQLite analyst feedback store (real / false / unsure)
│   └── monitoring.py            # PSI drift checks & 28-day delayed-label monthly retraining
├── reports/                     # Saved JSON summaries and PNG charts (Phases 1–8)
├── tests/                       # pytest suite (leakage proofs, metrics, SHAP, SQLite, PSI)
├── requirements.txt
└── .streamlit/config.toml       # Dark theme configuration
```

---

## Run Locally

### Quick demo mode (no 950 MB download needed!)
Uses the compact `demo_data/` bundle (`1.04 MB`):

```bash
git clone https://github.com/Krish-W4U/Mule-Hunter.git
cd Mule-Hunter
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### Full pipeline (with raw SAML-D CSV)
1. Download `SAML-D.csv` from Kaggle (`berkanoztas/synthetic-transaction-monitoring-dataset-aml`) and place it at `data/SAML-D.csv`.
2. Run each phase in order:
   ```bash
   python3 -m src.data_loader      # Phase 1a: CSV -> Parquet
   python3 -m src.eda              # Phase 1b: EDA & plots
   python3 -m src.rule_baseline    # Phase 2:  70/15/15 split & rule baseline (val only)
   python3 -m src.features         # Phase 3:  62 past-only features
   python3 -m src.train            # Phase 4:  LightGBM training & tuning (val only)
   python3 -m src.evaluate         # Phase 5:  Untouched TEST report & Scatter-Gather holdout
   python3 -m src.explainer        # Phase 6:  SHAP plain-English reasons & Money Map edges
   python3 -m src.monitoring       # Phase 8:  PSI drift & 28-day delayed-label retraining
   ```
3. Run the automated test suite:
   ```bash
   pytest -v
   ```

---

## Deploy Online Demo (Streamlit Community Cloud)

Because `app/streamlit_app.py` automatically falls back to `demo_data/` (`1.04 MB`) when `data/processed/` is absent, free Streamlit Community Cloud runs it with minimal RAM:

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** → select repository `Krish-W4U/Mule-Hunter`, branch `main`.
3. Set **Main file path** to `app/streamlit_app.py` and click **Deploy**.
4. *(Optional)* Paste your deployed `.streamlit.app` URL into the **STREAMLIT DEMO** button inside `index.html`.

---

## Honest Limits & Risks

- **Synthetic data:** SAML-D is computer-generated. Normal accounts follow cleaner templates than real bank customers, and normal amounts never exceed `999,962.19` while suspicious transfers reach `12.6M`. Daily suspicious counts also follow a smooth ~30-day synthetic wave. Expect **substantially lower** PR-AUC on real banking data.
- **Partial boundary days:** Day 1 (`2022-10-07`) starts at `10:35` and the last day (`2023-08-23`) ends at `10:57`.
- **Overlapping held-out typology:** `Scatter-Gather` still achieved `83.3%` R@100 when held out (with a −13.1 pt confidence drop) largely because similar patterns (`Gather-Scatter`, `Layered_Fan_In/Out`) remained in training. A truly novel real-world scheme with no cousin pattern could drop sharply.
- **Drifting lifetime features:** Cumulative counts (`past_in_tx_cum`, `past_out_tx_cum`) grow monotonically over time (`PSI > 0.25`). A production v2 should replace raw lifetime sums with fixed-window stats (e.g., 30d/90d).
- **Delayed labels:** Confirmed fraud labels arrive weeks late; models must be retrained only on matured labels.
- **Adaptive criminals:** Real fraudsters change tactics to evade static signals.
- **False positives on honest accounts:** Charities, small shops, and event collectors can resemble mule fan-in/pass-through behavior. **A human must always make the final decision.**
- **Data privacy:** Never upload real customer or transaction data to this demo.

---

## Done Checklist

- [x] Data loads cleanly in chunks to Parquet and is split chronologically (70/15/15)
- [x] Rule baseline has real validation and test results
- [x] LightGBM model is compared honestly against the baseline (with leakage checks + held-out typology)
- [x] Every top alert shows clear plain-English SHAP reasons
- [x] Dashboard runs with Alert List, Account Page, Money Map, and Results views + SQLite feedback
- [x] Online demo bundle (`demo_data/`, 1.04 MB) is ready for Streamlit Community Cloud
- [x] `README.md` and `index.html` clearly state the data is synthetic and list all limits

---

## Data License & Attribution

SAML-D dataset by **Berkan Öztas** (`berkanoztas/synthetic-transaction-monitoring-dataset-aml` on Kaggle), licensed under **CC BY-NC-SA 4.0** (Attribution – NonCommercial – ShareAlike). Code in this repository is for educational and portfolio use.
