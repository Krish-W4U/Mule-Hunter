"""Phase 2: Simple, transparent, past-only rule baseline at the account-day level.

Rule logic (plain English):
- A classic money mule receives money from multiple senders (or collects cash),
  then quickly forwards most of that money onward to other accounts.
- We build two simple baselines with NO machine learning:
  1. Binary Mule Rule: flag an account-day if it both receives and sends money
     with >= 50% pass-through AND connects to >= 2 senders OR >= 2 receivers.
  2. Heuristic Risk Score (0-100): a simple weighted score combining fan-in,
     fan-out, same-day pass-through ratio, and higher-risk payment channels
     (cash, cross-border, currency mismatch) seen in Phase 1 EDA.

Important discipline:
- Uses ONLY transactions on calendar day D (never D+1 or later).
- NEVER reads Is_laundering or Laundering_type as rule inputs.
- Evaluated on the VALIDATION split in Phase 2 so the TEST split stays locked
  for the final report in Phase 5.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import FORBIDDEN_MODEL_INPUTS, LABEL_COL, PROCESSED_PARQUET_PATH
from src.data_loader import load_transactions
from src.metrics import evaluate_account_day_ranking, evaluate_binary_rule
from src.splits import (
    PHASE2_REPORT_DIR,
    SPLIT_FILE,
    TimeSplit,
    compute_time_split,
    summarize_splits,
)

# Exact columns allowed as inputs into the rule scorer
RULE_FEATURE_COLUMNS = [
    "unique_senders_d",
    "unique_receivers_d",
    "in_amount_d",
    "out_amount_d",
    "passthrough_ratio_d",
    "cross_border_tx_d",
    "fx_mismatch_tx_d",
    "cash_tx_d",
]


def build_daily_account_stats(
    df: pd.DataFrame,
    origin_date: str,
    include_label: bool = False,
) -> pd.DataFrame:
    """Aggregate transactions to one row per (day_idx, account).

    Strict causality: every column for (day_idx=D, account=A) is computed
    solely from transactions occurring on calendar day D.
    """
    origin = pd.Timestamp(origin_date)
    day_idx = (df["timestamp"].dt.floor("D") - origin).dt.days.astype("int16")

    cross_border = (
        df["Sender_bank_location"].astype(str) != df["Receiver_bank_location"].astype(str)
    ).astype("int8")
    fx_mismatch = (
        df["Payment_currency"].astype(str) != df["Received_currency"].astype(str)
    ).astype("int8")
    is_cash = df["Payment_type"].astype(str).isin(["Cash Deposit", "Cash Withdrawal"]).astype("int8")

    # Incoming view (Receiver_account)
    in_work = pd.DataFrame(
        {
            "day_idx": day_idx.to_numpy(),
            "account": df["Receiver_account"].to_numpy(),
            "counterparty": df["Sender_account"].to_numpy(),
            "amount": df["Amount"].to_numpy(),
            "cross_border": cross_border.to_numpy(),
            "fx_mismatch": fx_mismatch.to_numpy(),
            "is_cash": is_cash.to_numpy(),
        }
    )
    if include_label:
        in_work["label"] = df[LABEL_COL].to_numpy()

    in_agg_spec: dict[str, tuple[str, str]] = {
        "in_tx_d": ("amount", "count"),
        "in_amount_d": ("amount", "sum"),
        "unique_senders_d": ("counterparty", "nunique"),
        "cb_in": ("cross_border", "sum"),
        "fx_in": ("fx_mismatch", "sum"),
        "cash_in": ("is_cash", "sum"),
    }
    if include_label:
        in_agg_spec["label_in"] = ("label", "max")
    in_daily = in_work.groupby(["day_idx", "account"], sort=False).agg(**in_agg_spec).reset_index()
    del in_work

    # Outgoing view (Sender_account)
    out_work = pd.DataFrame(
        {
            "day_idx": day_idx.to_numpy(),
            "account": df["Sender_account"].to_numpy(),
            "counterparty": df["Receiver_account"].to_numpy(),
            "amount": df["Amount"].to_numpy(),
            "cross_border": cross_border.to_numpy(),
            "fx_mismatch": fx_mismatch.to_numpy(),
            "is_cash": is_cash.to_numpy(),
        }
    )
    if include_label:
        out_work["label"] = df[LABEL_COL].to_numpy()

    out_agg_spec: dict[str, tuple[str, str]] = {
        "out_tx_d": ("amount", "count"),
        "out_amount_d": ("amount", "sum"),
        "unique_receivers_d": ("counterparty", "nunique"),
        "cb_out": ("cross_border", "sum"),
        "fx_out": ("fx_mismatch", "sum"),
        "cash_out": ("is_cash", "sum"),
    }
    if include_label:
        out_agg_spec["label_out"] = ("label", "max")
    out_daily = out_work.groupby(["day_idx", "account"], sort=False).agg(**out_agg_spec).reset_index()
    del out_work

    # Combine incoming & outgoing views for each (day_idx, account)
    daily = in_daily.merge(out_daily, on=["day_idx", "account"], how="outer")
    del in_daily, out_daily

    count_cols = [
        "in_tx_d",
        "unique_senders_d",
        "cb_in",
        "fx_in",
        "cash_in",
        "out_tx_d",
        "unique_receivers_d",
        "cb_out",
        "fx_out",
        "cash_out",
    ]
    for col in count_cols:
        daily[col] = daily[col].fillna(0).astype("int32")

    for col in ("in_amount_d", "out_amount_d"):
        daily[col] = daily[col].fillna(0.0).astype("float64")

    daily["cross_border_tx_d"] = (daily["cb_in"] + daily["cb_out"]).astype("int32")
    daily["fx_mismatch_tx_d"] = (daily["fx_in"] + daily["fx_out"]).astype("int32")
    daily["cash_tx_d"] = (daily["cash_in"] + daily["cash_out"]).astype("int32")

    # Pass-through ratio: 1.0 when money in and money out are nearly equal
    both_active = (daily["in_amount_d"] > 0) & (daily["out_amount_d"] > 0)
    min_io = np.minimum(daily["in_amount_d"].to_numpy(), daily["out_amount_d"].to_numpy())
    max_io = np.maximum(daily["in_amount_d"].to_numpy(), daily["out_amount_d"].to_numpy())
    pt = np.where(both_active.to_numpy(), min_io / np.maximum(max_io, 1e-9), 0.0)
    daily["passthrough_ratio_d"] = pt.astype("float32")

    keep_cols = ["day_idx", "account"] + RULE_FEATURE_COLUMNS
    if include_label:
        lbl_in = daily["label_in"].fillna(0).astype("int8")
        lbl_out = daily["label_out"].fillna(0).astype("int8")
        daily[LABEL_COL] = np.maximum(lbl_in.to_numpy(), lbl_out.to_numpy()).astype("int8")
        keep_cols.append(LABEL_COL)

    return daily[keep_cols]


def score_rule_baseline(features_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute binary mule rule flag and 0-100 ranking scores.

    Explicitly rejects forbidden label/typology columns if accidentally passed.
    """
    overlap = FORBIDDEN_MODEL_INPUTS.intersection(features_df.columns)
    if overlap:
        raise ValueError(f"Forbidden columns passed into rule scorer: {sorted(overlap)}")

    u_send = features_df["unique_senders_d"].to_numpy(dtype=np.float64)
    u_recv = features_df["unique_receivers_d"].to_numpy(dtype=np.float64)
    in_amt = features_df["in_amount_d"].to_numpy(dtype=np.float64)
    out_amt = features_df["out_amount_d"].to_numpy(dtype=np.float64)
    pt = features_df["passthrough_ratio_d"].to_numpy(dtype=np.float64)
    cb = features_df["cross_border_tx_d"].to_numpy(dtype=np.float64)
    fx = features_df["fx_mismatch_tx_d"].to_numpy(dtype=np.float64)
    cash = features_df["cash_tx_d"].to_numpy(dtype=np.float64)

    # 1. Hard binary rule (receive from >=2 or pay >=2, and pass through >=50%)
    binary_flag = (
        (in_amt > 0)
        & (out_amt > 0)
        & (pt >= 0.50)
        & ((u_send >= 2) | (u_recv >= 2))
    ).astype(np.int8)

    # 2. Pure flow score (fan-in + fan-out + pass-through only, 0-100)
    fan_in_term = np.minimum(np.log1p(u_send) / np.log1p(10.0), 1.0)
    fan_out_term = np.minimum(np.log1p(u_recv) / np.log1p(10.0), 1.0)
    flow_score = 100.0 * (0.35 * fan_in_term + 0.25 * fan_out_term + 0.40 * pt)

    # 3. Combined simple rule score (flow + risky channel flags, 0-100)
    channel_term = np.minimum((cb + fx + cash) / 2.0, 1.0)
    combined_score = (
        25.0 * fan_in_term
        + 20.0 * fan_out_term
        + 30.0 * pt
        + 25.0 * channel_term
    )

    return {
        "binary_flag": binary_flag,
        "flow_score": flow_score.astype(np.float32),
        "combined_score": combined_score.astype(np.float32),
    }


def run_phase2(
    parquet_path: Path = PROCESSED_PARQUET_PATH,
    out_dir: Path = PHASE2_REPORT_DIR,
) -> dict[str, Any]:
    """Build chronological split, summarize splits, and evaluate rule baseline on val."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_transactions(parquet_path, as_categorical=True)
    split = compute_time_split(df["timestamp"])
    split.save(SPLIT_FILE)

    split_summary = summarize_splits(df, split)
    (out_dir / "split_summary.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )

    # Build account-day table strictly for VALIDATION days only (test stays locked!)
    val_tx = df.loc[split.split_mask(df["timestamp"], "val")].copy()
    del df  # free RAM immediately

    val_daily = build_daily_account_stats(val_tx, origin_date=split.origin_date, include_label=True)
    del val_tx

    # Strictly separate features from label before calling rule scorer
    X_val = val_daily[RULE_FEATURE_COLUMNS]
    y_val = val_daily[LABEL_COL].to_numpy()
    day_val = val_daily["day_idx"].to_numpy()

    outputs = score_rule_baseline(X_val)

    baseline_report = {
        "split_evaluated": "val",
        "test_set_status": "LOCKED (untouched until final evaluation in Phase 5)",
        "date_range": f"{split.val_start} -> {split.val_end}",
        "binary_rule": {
            "description": "in_amount > 0 AND out_amount > 0 AND passthrough_ratio >= 0.50 AND (unique_senders >= 2 OR unique_receivers >= 2)",
            "metrics": evaluate_binary_rule(y_val, outputs["binary_flag"]),
        },
        "flow_only_score": {
            "description": "0-100 score: 35% fan-in + 25% fan-out + 40% same-day pass-through",
            "metrics": evaluate_account_day_ranking(day_val, y_val, outputs["flow_score"]),
        },
        "combined_rule_score": {
            "description": "0-100 score: 25% fan-in + 20% fan-out + 30% pass-through + 25% cash/cross-border/FX channels",
            "metrics": evaluate_account_day_ranking(day_val, y_val, outputs["combined_score"]),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    (out_dir / "baseline_val_metrics.json").write_text(
        json.dumps(baseline_report, indent=2), encoding="utf-8"
    )
    return {"split_summary": split_summary, "baseline_val": baseline_report}


def main() -> None:
    res = run_phase2()
    ss = res["split_summary"]
    b = res["baseline_val"]

    print("=== PHASE 2 TIME SPLIT (70 / 15 / 15 BY WHOLE DAYS) ===")
    sb = ss["split_boundaries"]
    for name in ("train", "val", "test"):
        s = ss["splits"][name]
        start = sb[f"{name}_start"]
        end = sb[f"{name}_end"]
        print(
            f"{name.upper():5s}: {start} -> {end} | {s['days']:3d} days ({s['day_share_pct']:5.2f}%) | "
            f"{s['rows']:>9,} tx ({s['row_share_pct']:5.2f}%) | "
            f"{s['suspicious_tx']:>5,} susp tx ({s['tx_suspicious_rate_pct']:.4f}%) | "
            f"{s['positive_account_days']:>5,}/{s['account_days']:>9,} pos acct-days ({s['account_day_positive_rate_pct']:.4f}%)"
        )

    print("\n=== PHASE 2 RULE BASELINE (VALIDATION SET ONLY; TEST LOCKED) ===")
    br = b["binary_rule"]["metrics"]
    print(
        f"Binary rule -> flagged: {br['flagged_account_days']:,} ({br['flag_rate_pct']}%) | "
        f"caught: {br['true_catches']:,} | false alarms: {br['false_alarms']:,} | "
        f"recall: {br['recall']:.4f} | precision: {br['precision']:.4f} | "
        f"FA/catch: {br['false_alarms_per_true_catch']}"
    )
    for key, label in (("flow_only_score", "Flow-only score"), ("combined_rule_score", "Combined rule score")):
        m = b[key]["metrics"]
        print(f"\n{label} -> PR-AUC: {m['pr_auc']:.6f} (random={m['random_baseline_pr_auc']:.6f}, lift={m['pr_auc_lift_vs_random']}x)")
        for kname, km in m["at_k"].items():
            print(
                f"  {kname:7s}: mean daily Recall={km['mean_daily_recall']:.4f} | "
                f"pooled Recall={km['pooled_recall']:.4f} | "
                f"caught={km['true_catches']:,} | FA={km['false_alarms']:,} | "
                f"FA/catch={km['false_alarms_per_true_catch']}"
            )
    print(f"\nElapsed: {b['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
