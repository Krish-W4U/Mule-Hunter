"""Phase 6: SHAP explainability translated into short plain-English reasons.

How it works (in simple words):
- LightGBM outputs a raw log-odds score for each (account, day) alert.
- SHAP splits that score into exact per-feature contributions:
    * positive SHAP = pushed risk UP (warning sign)
    * negative SHAP = pushed risk DOWN (calming sign)
- We turn the top 3 warning signs and top 2 calming signs into short,
  readable sentences with the real values for that account and day.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import LABEL_COL, PROCESSED_PARQUET_PATH, REPORTS_DIR, TYPOLOGY_COL
from src.data_loader import load_transactions
from src.evaluate import TEST_PREDICTIONS_PATH
from src.features import FEATURE_COLUMNS, FEATURES_PARQUET_PATH, POSITIVE_TYPOLOGY_MAP_PATH
from src.splits import SPLIT_FILE, TimeSplit
from src.train import BEST_MODEL_PATH, assert_safe_features

PHASE6_REPORT_DIR = REPORTS_DIR / "phase6"
ALERTS_WITH_SHAP_PATH = PROCESSED_PARQUET_PATH.parent / "alerts_top100_with_shap.parquet"
ALERT_EDGES_PATH = PROCESSED_PARQUET_PATH.parent / "alert_edges_sample.parquet"


def _fmt_num(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if abs(val) >= 10_000:
        return f"{val:,.0f}"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val)):,}"
    return f"{val:,.2f}"


def _fmt_duration(sec: float) -> str:
    if sec < 60:
        return f"{int(round(sec))} sec"
    if sec < 3600:
        return f"{sec / 60:.0f} min"
    if sec < 86400:
        return f"{sec / 3600:.1f} hr"
    return f"{sec / 86400:.1f} days"


def explain_feature_reason(feature: str, value: float, shap_val: float) -> str:
    """Translate a single (feature, value, shap_value) into plain English."""
    direction = "pushes risk up" if shap_val > 0 else "lowers risk"

    if value is None or (isinstance(value, float) and math.isnan(value)):
        nan_map = {
            "days_since_prev_active": "First observed active day (no prior history)",
            "min_tx_gap_sec_1d": "No previous transaction gap on record",
            "min_in_to_out_sec_1d": "No outgoing transfer after incoming money today",
            "mean_in_to_out_sec_1d": "No outgoing turnaround time to measure today",
        }
        return f"{nan_map.get(feature, f'{feature} not available')} ({direction})"

    v = float(value)
    pct = f"{v * 100:.0f}%"

    templates: dict[str, str] = {
        # Volume & amounts
        "in_tx_1d": f"Received {_fmt_num(v)} transfers today",
        "out_tx_1d": f"Sent {_fmt_num(v)} transfers today",
        "total_tx_1d": f"Total of {_fmt_num(v)} transfers today",
        "in_amt_1d": f"Received {_fmt_num(v)} total today",
        "out_amt_1d": f"Sent {_fmt_num(v)} total today",
        "total_amt_1d": f"Total volume of {_fmt_num(v)} today",
        "net_flow_1d": f"Net flow (in minus out) of {_fmt_num(v)} today",
        "max_in_amt_1d": f"Largest incoming transfer today was {_fmt_num(v)}",
        "max_out_amt_1d": f"Largest outgoing transfer today was {_fmt_num(v)}",
        "max_tx_amt_1d": f"Largest single transfer today was {_fmt_num(v)}",
        "min_tx_amt_1d": f"Smallest transfer today was {_fmt_num(v)}",
        "mean_in_amt_1d": f"Average incoming transfer was {_fmt_num(v)}",
        "mean_out_amt_1d": f"Average outgoing transfer was {_fmt_num(v)}",
        # Channels
        "cross_border_tx_1d": f"{_fmt_num(v)} cross-border transfers today",
        "cross_border_ratio_1d": f"{pct} of today's transfers were cross-border",
        "fx_mismatch_tx_1d": f"{_fmt_num(v)} currency-mismatch transfers today",
        "fx_mismatch_ratio_1d": f"{pct} of today's transfers changed currency",
        "cash_deposit_tx_1d": f"{_fmt_num(v)} cash deposits today",
        "cash_withdrawal_tx_1d": f"{_fmt_num(v)} cash withdrawals today",
        "cash_tx_ratio_1d": f"Cash made up {pct} of today's transfers",
        # Fan-in & fan-out
        "unique_senders_1d": f"Paid by {_fmt_num(v)} different senders today",
        "unique_receivers_1d": f"Paid {_fmt_num(v)} different receivers today",
        "fan_in_out_diff_1d": f"Sender-minus-receiver count gap of {_fmt_num(v)} today",
        "fan_ratio_1d": f"Sender-to-receiver ratio of {v:.2f} today",
        "new_senders_1d": f"{_fmt_num(v)} brand-new senders seen for the first time today",
        "new_receivers_1d": f"{_fmt_num(v)} brand-new receivers seen for the first time today",
        "new_sender_ratio_1d": f"{pct} of today's senders were brand new",
        "new_receiver_ratio_1d": f"{pct} of today's receivers were brand new",
        "sum_unique_senders_7d": f"Accumulated {_fmt_num(v)} daily-sender connections over the past 7 days",
        "sum_unique_receivers_7d": f"Accumulated {_fmt_num(v)} daily-receiver connections over the past 7 days",
        "in_tx_7d": f"Received {_fmt_num(v)} transfers over the past 7 days",
        "out_tx_7d": f"Sent {_fmt_num(v)} transfers over the past 7 days",
        "total_tx_7d": f"{_fmt_num(v)} total transfers over the past 7 days",
        "in_amt_7d": f"Received {_fmt_num(v)} total over the past 7 days",
        "out_amt_7d": f"Sent {_fmt_num(v)} total over the past 7 days",
        "active_days_7d": f"Active on {_fmt_num(v)} of the last 7 days",
        "active_days_30d": f"Active on {_fmt_num(v)} of the last 30 days",
        # Speed
        "passthrough_ratio_1d": f"Same-day pass-through ratio of {pct}",
        "passthrough_ratio_7d": f"7-day pass-through ratio of {pct}",
        "min_in_to_out_sec_1d": f"Fastest money-in to money-out gap was {_fmt_duration(v)}",
        "mean_in_to_out_sec_1d": f"Average money-in to money-out gap was {_fmt_duration(v)}",
        "rapid_turnaround_1h_count_1d": f"{_fmt_num(v)} transfers left within 1 hour of arriving",
        "min_tx_gap_sec_1d": f"Shortest gap between transfers was {_fmt_duration(v)}",
        "tx_span_sec_1d": f"Activity span today was {_fmt_duration(v)}",
        "tx_per_hour_1d": f"Transfer pace of {v:.1f} tx/hour today",
        # Burst & history
        "is_first_active_day": "Brand-new account (first active day)" if v >= 0.5 else "Established account (seen on earlier days)",
        "days_since_prev_active": f"Last active {_fmt_num(v)} days ago",
        "past_in_tx_cum": f"Had {_fmt_num(v)} earlier incoming transfers before today",
        "past_out_tx_cum": f"Had {_fmt_num(v)} earlier outgoing transfers before today",
        "tx_burst_ratio_vs_7d": f"Transfer count is {v:.1f}x its prior 7-day baseline",
        "amt_burst_ratio_vs_7d": f"Transfer value is {v:.1f}x its prior 7-day baseline",
        "tx_burst_ratio_vs_30d": f"Transfer count is {v:.1f}x its prior 30-day baseline",
        "amt_burst_ratio_vs_30d": f"Transfer value is {v:.1f}x its prior 30-day baseline",
        "amt_vs_past_max_ratio": f"Largest tx today is {v:.2f}x its past record",
        # Layering
        "is_relay_1d": "Both received and sent money today (relay)" if v >= 0.5 else "One-way activity only today (not a relay)",
        "is_relay_7d": "Both received and sent money in the past 7 days" if v >= 0.5 else "One-way activity only in the past 7 days",
        "upstream_relay_senders_1d": f"Paid by {_fmt_num(v)} senders that also forwarded money recently",
        "upstream_max_in_deg_7d": f"Busiest sender had {_fmt_num(v)} recent incoming connections",
        "upstream_mean_passthrough_1d": f"Senders had an average pass-through ratio of {pct}",
        "downstream_senders_count_1d": f"{_fmt_num(v)} receivers also sent money onward recently",
        "downstream_max_out_deg_7d": f"Busiest receiver had {_fmt_num(v)} recent outgoing connections",
        "reciprocal_counterparties_7d": f"Traded back and forth with {_fmt_num(v)} counterparties in 7 days",
    }
    text = templates.get(feature, f"{feature} = {_fmt_num(v)}")
    return f"{text} ({direction})"


def format_alert_explanation(
    row_values: np.ndarray,
    shap_row: np.ndarray,
    feature_names: list[str],
    top_up: int = 3,
    top_down: int = 2,
) -> dict[str, Any]:
    """Return top risk-increasing reasons, top calming reasons, and a compact summary."""
    order_desc = np.argsort(-shap_val_arr(shap_row))
    order_asc = order_desc[::-1]

    up_items = []
    for idx in order_desc:
        sv = float(shap_row[idx])
        if sv <= 0:
            break
        feat = feature_names[idx]
        val = float(row_values[idx])
        up_items.append(
            {
                "feature": feat,
                "value": None if math.isnan(val) else round(val, 4),
                "shap": round(sv, 4),
                "reason": explain_feature_reason(feat, val, sv),
            }
        )
        if len(up_items) >= top_up:
            break

    down_items = []
    for idx in order_asc:
        sv = float(shap_row[idx])
        if sv >= 0:
            break
        feat = feature_names[idx]
        val = float(row_values[idx])
        down_items.append(
            {
                "feature": feat,
                "value": None if math.isnan(val) else round(val, 4),
                "shap": round(sv, 4),
                "reason": explain_feature_reason(feat, val, sv),
            }
        )
        if len(down_items) >= top_down:
            break

    summary_parts = [it["reason"].replace(" (pushes risk up)", "") for it in up_items[:2]]
    summary_reason = "; ".join(summary_parts) if summary_parts else "Score driven mainly by combined low-level signals"
    return {
        "top_reasons_up": up_items,
        "top_reasons_down": down_items,
        "summary_reason": summary_reason,
    }


def shap_val_arr(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _save_global_shap_plot(
    shap_values: np.ndarray,
    feature_names: list[str],
    out_path: Path,
    top_n: int = 18,
) -> list[dict[str, Any]]:
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]

    top_feats = [feature_names[i] for i in order][::-1]
    top_vals = [float(mean_abs[i]) for i in order][::-1]

    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(top_feats, top_vals, color="#0d9488")
    ax.set_xlabel("Mean |SHAP value| (impact on risk log-odds)")
    ax.set_title("Global SHAP Importance on Top-100 Daily TEST Alerts")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in order
    ]


def build_alert_subgraph_edges(
    alerts_df: pd.DataFrame,
    split: TimeSplit,
    raw_parquet_path: Path = PROCESSED_PARQUET_PATH,
    lookback_days: int = 1,
    max_edges_per_alert: int = 40,
) -> pd.DataFrame:
    """Save compact transaction edges around the top alerts for the NetworkX Money Map.

    Keeps the demo dataset tiny and fast: stores only transactions touching
    flagged alert accounts on [day - lookback_days, day] (capped per alert).
    """
    raw_tx = load_transactions(raw_parquet_path, as_categorical=False)
    origin = pd.Timestamp(split.origin_date)
    # Filter raw transactions to test window (minus lookback) for low RAM
    min_ts = pd.Timestamp(split.test_start) - pd.Timedelta(days=lookback_days)
    raw_tx = raw_tx.loc[raw_tx["timestamp"] >= min_ts].copy()
    raw_tx["tx_day_idx"] = (raw_tx["timestamp"].dt.floor("D") - origin).dt.days.astype("int16")

    alert_accts = set(alerts_df["account"].unique())
    mask = raw_tx["Sender_account"].isin(alert_accts) | raw_tx["Receiver_account"].isin(alert_accts)
    sub = raw_tx.loc[mask, [
        "timestamp", "tx_day_idx", "Sender_account", "Receiver_account",
        "Amount", "Payment_currency", "Received_currency",
        "Sender_bank_location", "Receiver_bank_location", "Payment_type",
        LABEL_COL,
    ]].copy()
    del raw_tx

    # Attach only relevant edges per (day_idx, account) alert
    # Index by account for super fast lookup across 4,800 alerts
    sender_groups = sub.groupby("Sender_account").indices
    recv_groups = sub.groupby("Receiver_account").indices

    edge_chunks = []
    for row in alerts_df[["day_idx", "account"]].itertuples(index=False):
        d = int(row.day_idx)
        a = int(row.account)
        idx_s = sender_groups.get(a, np.empty(0, dtype=np.int64))
        idx_r = recv_groups.get(a, np.empty(0, dtype=np.int64))
        if len(idx_s) == 0 and len(idx_r) == 0:
            continue
        idx = np.union1d(idx_s, idx_r)
        local = sub.iloc[idx]
        local = local[(local["tx_day_idx"] <= d) & (local["tx_day_idx"] >= d - lookback_days)]
        if len(local) > max_edges_per_alert:
            # Keep largest-amount transfers first so money map highlights main flows
            local = local.nlargest(max_edges_per_alert, "Amount")
        local = local.assign(alert_day_idx=np.int16(d), alert_account=np.int64(a))
        edge_chunks.append(local)

    if not edge_chunks:
        return pd.DataFrame()
    edges_df = pd.concat(edge_chunks, ignore_index=True)
    edges_df["Amount"] = edges_df["Amount"].astype("float32")
    return edges_df


def run_phase6(
    top_k_per_day: int = 100,
    model_path: Path = BEST_MODEL_PATH,
    test_preds_path: Path = TEST_PREDICTIONS_PATH,
    features_path: Path = FEATURES_PARQUET_PATH,
    typo_map_path: Path = POSITIVE_TYPOLOGY_MAP_PATH,
    split_path: Path = SPLIT_FILE,
    out_alerts_path: Path = ALERTS_WITH_SHAP_PATH,
    out_edges_path: Path = ALERT_EDGES_PATH,
    report_dir: Path = PHASE6_REPORT_DIR,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert_safe_features(FEATURE_COLUMNS)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_alerts_path.parent.mkdir(parents=True, exist_ok=True)

    split = TimeSplit.load(split_path)
    origin = pd.Timestamp(split.origin_date)

    # Select Top-K alerts per day from TEST predictions
    tp = pd.read_parquet(test_preds_path)
    tp = tp.sort_values(["day_idx", "risk_score"], ascending=[True, False], kind="mergesort")
    tp["rank_in_day"] = tp.groupby("day_idx", sort=False).cumcount() + 1
    alerts = tp[tp["rank_in_day"] <= top_k_per_day].copy().reset_index(drop=True)
    del tp

    alerts["date"] = (origin + pd.to_timedelta(alerts["day_idx"].astype(int), unit="D")).dt.strftime("%Y-%m-%d")

    # Join post-hoc synthetic typology name (strictly for reporting / learning toggle)
    typo_map = pd.read_parquet(typo_map_path)
    alerts = alerts.merge(typo_map, on=["day_idx", "account"], how="left")
    alerts[TYPOLOGY_COL] = alerts[TYPOLOGY_COL].fillna("Normal (no suspicious tx)")

    # Join the 62 strictly past-only features for those exact alerts
    feat_test = pd.read_parquet(
        features_path,
        columns=["day_idx", "account"] + FEATURE_COLUMNS,
        filters=[("day_idx", ">=", split.test_start_day)],
    )
    alerts = alerts.merge(feat_test, on=["day_idx", "account"], how="left")
    del feat_test

    # Compute exact TreeSHAP values using the `shap` library
    print(f"Computing SHAP values for {len(alerts):,} top-{top_k_per_day}/day alerts...", flush=True)
    booster = lgb.Booster(model_file=str(model_path))
    explainer = shap.TreeExplainer(booster)
    X_alerts = alerts[FEATURE_COLUMNS]
    raw_shap = explainer.shap_values(X_alerts)
    # LightGBM binary TreeExplainer may return a list [class0, class1] or a 2D array
    if isinstance(raw_shap, list):
        shap_matrix = np.asarray(raw_shap[1], dtype=np.float32)
        base_val = float(explainer.expected_value[1])
    else:
        shap_matrix = np.asarray(raw_shap, dtype=np.float32)
        ev = explainer.expected_value
        base_val = float(ev[1] if isinstance(ev, (list, np.ndarray)) and len(ev) > 1 else np.asarray(ev).item())

    # Sanity check SHAP additivity on first 200 rows
    margins = booster.predict(X_alerts.iloc[:200], raw_score=True)
    reconstructed = base_val + shap_matrix[:200].sum(axis=1)
    max_additivity_err = float(np.max(np.abs(margins - reconstructed)))

    # Translate SHAP values to plain English for every alert
    X_np = X_alerts.to_numpy(dtype=np.float64)
    summaries: list[str] = []
    reasons_up_json: list[str] = []
    reasons_down_json: list[str] = []
    for i in range(len(alerts)):
        exp = format_alert_explanation(X_np[i], shap_matrix[i], FEATURE_COLUMNS)
        summaries.append(exp["summary_reason"])
        reasons_up_json.append(json.dumps(exp["top_reasons_up"]))
        reasons_down_json.append(json.dumps(exp["top_reasons_down"]))

    alerts["summary_reason"] = summaries
    alerts["top_reasons_up_json"] = reasons_up_json
    alerts["top_reasons_down_json"] = reasons_down_json
    alerts["shap_base_value"] = np.float32(base_val)

    # Global SHAP plot
    top_global = _save_global_shap_plot(
        shap_matrix,
        FEATURE_COLUMNS,
        report_dir / "shap_global_importance.png",
    )

    alerts.to_parquet(out_alerts_path, index=False, compression="zstd")

    # Build compact subgraph edges for the Streamlit NetworkX Money Map
    print("Building compact 1-hop subgraph edges for Money Map...", flush=True)
    edges_df = build_alert_subgraph_edges(alerts, split)
    edges_df.to_parquet(out_edges_path, index=False, compression="zstd")

    alerts_mb = out_alerts_path.stat().st_size / (1024**2)
    edges_mb = out_edges_path.stat().st_size / (1024**2)

    # Grab 3 real plain-English examples (2 true catches + 1 false alarm)
    tp_examples = alerts[alerts[LABEL_COL] == 1].nlargest(2, "risk_score")
    fp_examples = alerts[alerts[LABEL_COL] == 0].nlargest(1, "risk_score")
    sample_explanations = []
    for _, r in pd.concat([tp_examples, fp_examples]).iterrows():
        sample_explanations.append(
            {
                "date": r["date"],
                "account": int(r["account"]),
                "rank_in_day": int(r["rank_in_day"]),
                "risk_score": round(float(r["risk_score"]), 2),
                "true_label_synthetic": int(r[LABEL_COL]),
                "typology_posthoc": str(r[TYPOLOGY_COL]),
                "top_reasons_up": json.loads(r["top_reasons_up_json"]),
                "top_reasons_down": json.loads(r["top_reasons_down_json"]),
            }
        )

    summary = {
        "top_k_per_day": top_k_per_day,
        "total_alerts_saved": int(len(alerts)),
        "true_catches_in_alerts": int(alerts[LABEL_COL].sum()),
        "false_alarms_in_alerts": int((alerts[LABEL_COL] == 0).sum()),
        "alerts_parquet_mb": round(alerts_mb, 2),
        "edges_rows": int(len(edges_df)),
        "edges_parquet_mb": round(edges_mb, 2),
        "shap_base_value": round(base_val, 5),
        "shap_max_additivity_error": round(max_additivity_err, 6),
        "top_global_shap_features": top_global,
        "sample_explanations": sample_explanations,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (report_dir / "phase6_shap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    s = run_phase6()
    print("\n=== PHASE 6 SHAP EXPLAINER COMPLETE ===")
    print(
        f"Alerts saved: {s['total_alerts_saved']:,} (catches={s['true_catches_in_alerts']:,}, "
        f"FA={s['false_alarms_in_alerts']:,}) | Size: {s['alerts_parquet_mb']:.2f} MB"
    )
    print(f"Money Map edges saved: {s['edges_rows']:,} | Size: {s['edges_parquet_mb']:.2f} MB")
    print(f"SHAP max additivity error (first 200 alerts): {s['shap_max_additivity_error']}")
    print(f"Elapsed: {s['elapsed_seconds']}s")
    print("\nSample Plain-English Alerts:")
    for ex in s["sample_explanations"]:
        print(
            f"  [{ex['date']} | Acct {ex['account']} | #{ex['rank_in_day']} | "
            f"Score={ex['risk_score']} | label={ex['true_label_synthetic']} ({ex['typology_posthoc']})]"
        )
        for u in ex["top_reasons_up"]:
            print(f"    + ({u['shap']:+.2f}) {u['reason']}")
        for d in ex["top_reasons_down"]:
            print(f"    - ({d['shap']:+.2f}) {d['reason']}")


if __name__ == "__main__":
    main()
