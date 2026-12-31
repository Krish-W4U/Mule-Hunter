"""Phase 3: Strictly past-only behavioral, speed, burst, and layering features.

Alert unit: one (day_idx, account) pair.
Causality guarantee:
  Every feature for (day D, account A) uses ONLY transactions with
  timestamp <= end of calendar day D. No future transaction is ever read, and
  no forbidden column (Is_laundering, Laundering_type) is ever used as input.

How we stay fast & light on a 16 GB laptop:
- Integer-encoded account IDs + sorted key (acct_id * stride + day_idx) let us
  compute exact calendar-day rolling windows (7d, 30d, lifetime-before-D) using
  NumPy prefix sums + searchsorted in < 1 second for 8.18M rows.
- Exact sender/receiver turnaround times (speed) use a single sorted merge-asof
  style pointer pass per account.
- Output is saved as float32/int32/int8 zstd Parquet (~300 MB on disk).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    FORBIDDEN_MODEL_INPUTS,
    LABEL_COL,
    PROCESSED_PARQUET_PATH,
    REPORTS_DIR,
    TYPOLOGY_COL,
)
from src.data_loader import load_transactions
from src.splits import SPLIT_FILE, TimeSplit

PHASE3_REPORT_DIR = REPORTS_DIR / "phase3"
FEATURES_PARQUET_PATH = PROCESSED_PARQUET_PATH.parent / "account_day_features.parquet"
POSITIVE_TYPOLOGY_MAP_PATH = PROCESSED_PARQUET_PATH.parent / "positive_account_day_typologies.parquet"

# Explicit ordered list of model input features (excludes account, day_idx, labels)
FEATURE_COLUMNS: list[str] = [
    # --- Volume & amounts (day D) ---
    "in_tx_1d",
    "out_tx_1d",
    "total_tx_1d",
    "in_amt_1d",
    "out_amt_1d",
    "total_amt_1d",
    "net_flow_1d",
    "max_in_amt_1d",
    "max_out_amt_1d",
    "max_tx_amt_1d",
    "min_tx_amt_1d",
    "mean_in_amt_1d",
    "mean_out_amt_1d",
    # --- Payment channels / geography (day D) ---
    "cross_border_tx_1d",
    "cross_border_ratio_1d",
    "fx_mismatch_tx_1d",
    "fx_mismatch_ratio_1d",
    "cash_deposit_tx_1d",
    "cash_withdrawal_tx_1d",
    "cash_tx_ratio_1d",
    # --- Fan-in & fan-out (day D + past 7d + exact new counterparties) ---
    "unique_senders_1d",
    "unique_receivers_1d",
    "fan_in_out_diff_1d",
    "fan_ratio_1d",
    "new_senders_1d",
    "new_receivers_1d",
    "new_sender_ratio_1d",
    "new_receiver_ratio_1d",
    "sum_unique_senders_7d",
    "sum_unique_receivers_7d",
    "in_tx_7d",
    "out_tx_7d",
    "total_tx_7d",
    "in_amt_7d",
    "out_amt_7d",
    "active_days_7d",
    "active_days_30d",
    # --- Speed & pass-through (past-only <= end of day D) ---
    "passthrough_ratio_1d",
    "passthrough_ratio_7d",
    "min_in_to_out_sec_1d",
    "mean_in_to_out_sec_1d",
    "rapid_turnaround_1h_count_1d",
    "min_tx_gap_sec_1d",
    "tx_span_sec_1d",
    "tx_per_hour_1d",
    # --- Burst vs account's own past (< D strictly) ---
    "is_first_active_day",
    "days_since_prev_active",
    "past_in_tx_cum",
    "past_out_tx_cum",
    "tx_burst_ratio_vs_7d",
    "amt_burst_ratio_vs_7d",
    "tx_burst_ratio_vs_30d",
    "amt_burst_ratio_vs_30d",
    "amt_vs_past_max_ratio",
    # --- Layering & 2-hop flow signals (strictly <= end of day D) ---
    "is_relay_1d",
    "is_relay_7d",
    "upstream_relay_senders_1d",
    "upstream_max_in_deg_7d",
    "upstream_mean_passthrough_1d",
    "downstream_senders_count_1d",
    "downstream_max_out_deg_7d",
    "reciprocal_counterparties_7d",
]

# Guard at import time: forbidden columns can never sneak into FEATURE_COLUMNS
assert not FORBIDDEN_MODEL_INPUTS.intersection(FEATURE_COLUMNS), "Forbidden column in FEATURE_COLUMNS!"
assert "account" not in FEATURE_COLUMNS and "day_idx" not in FEATURE_COLUMNS


def _rolling_sum_calendar(
    keys: np.ndarray,
    values: np.ndarray,
    window_days: int,
    strictly_prior: bool = False,
) -> np.ndarray:
    """Exact calendar-day rolling sum per account using prefix sums + searchsorted.

    Assumes rows are sorted by `keys = acct_id * stride + day_idx`, where
    `stride > max_day + window_days + 1` so subtraction never crosses accounts.
    If strictly_prior=False: sums over [D - (window_days - 1), D] (inclusive).
    If strictly_prior=True:  sums over [D - window_days, D - 1] (excludes day D).
    """
    n = len(keys)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    vals = values.astype(np.float64, copy=False)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(vals, out=csum[1:])

    left_idx = np.searchsorted(
        keys,
        keys - (window_days if strictly_prior else (window_days - 1)),
        side="left",
    )
    if strictly_prior:
        right_idx = np.arange(n, dtype=np.int64)
    else:
        right_idx = np.arange(1, n + 1, dtype=np.int64)
    return csum[right_idx] - csum[left_idx]


def _prior_expanding_sum(acct_ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Exact cumulative sum of `values` strictly BEFORE the current row within each account."""
    n = len(acct_ids)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    vals = values.astype(np.float64, copy=False)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(vals, out=csum[1:])

    _, first_idx = np.unique(acct_ids, return_index=True)
    # Broadcast group start index to each row (must be zero-initialized before accumulate!)
    group_start = np.zeros(n, dtype=np.int64)
    group_start[first_idx] = first_idx
    # Fill forward using maximum.accumulate since first_idx is strictly increasing
    group_start = np.maximum.accumulate(group_start)
    idx = np.arange(n, dtype=np.int64)
    return csum[idx] - csum[group_start]


def _prior_expanding_max(acct_ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Exact maximum of `values` strictly BEFORE the current row within each account (0 if first)."""
    n = len(acct_ids)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    is_new_acct = np.empty(n, dtype=bool)
    is_new_acct[0] = True
    is_new_acct[1:] = acct_ids[1:] != acct_ids[:-1]

    # Segment-wise running max by checking group changes via pandas groupby.cummax (fast in C)
    s = pd.Series(values.astype(np.float64, copy=False))
    cummax = s.groupby(acct_ids, sort=False).cummax().to_numpy()
    out[1:] = np.where(is_new_acct[1:], 0.0, cummax[:-1])
    return out


def _compute_speed_features(
    day_idx: np.ndarray,
    ts_sec: np.ndarray,
    senders: np.ndarray,
    receivers: np.ndarray,
) -> pd.DataFrame:
    """Compute strictly past-only turnaround & velocity stats per (day_idx, account).

    Uses an edge-event table sorted by (account, ts_sec, event_type) where
    incoming events (+1) come BEFORE outgoing events (-1) on equal timestamps.
    For every outgoing event, looks ONLY at the most recent prior incoming
    event for that same account.
    """
    n_tx = len(ts_sec)
    # Build combined events: incoming (is_in = 1) and outgoing (is_in = 0)
    ev_acct = np.concatenate([receivers, senders])
    ev_day = np.concatenate([day_idx, day_idx])
    ev_ts = np.concatenate([ts_sec, ts_sec])
    # Sort incoming (0) before outgoing (1) when timestamps tie so same-second relay works
    ev_kind = np.concatenate(
        [np.zeros(n_tx, dtype=np.int8), np.ones(n_tx, dtype=np.int8)]
    )

    order = np.lexsort((ev_kind, ev_ts, ev_acct))
    ev_acct = ev_acct[order]
    ev_day = ev_day[order]
    ev_ts = ev_ts[order]
    ev_kind = ev_kind[order]
    del order

    n_ev = len(ev_acct)
    same_prev_acct = np.empty(n_ev, dtype=bool)
    same_prev_acct[0] = False
    same_prev_acct[1:] = ev_acct[1:] == ev_acct[:-1]

    # Gap since account's previous transaction (any direction)
    tx_gap = np.full(n_ev, np.nan, dtype=np.float64)
    tx_gap[1:] = np.where(same_prev_acct[1:], ev_ts[1:] - ev_ts[:-1], np.nan)

    # Propagate last incoming position within each account group (using group boundaries)
    # Fast vectorized trick: encode position of last incoming event with maximum.accumulate
    in_pos = np.where(ev_kind == 0, np.arange(n_ev, dtype=np.int64), -1)
    grp_start = np.empty(n_ev, dtype=np.int64)
    grp_start[0] = 0
    grp_start[1:] = np.where(same_prev_acct[1:], 0, np.arange(1, n_ev, dtype=np.int64))
    grp_start = np.maximum.accumulate(grp_start)
    last_in_pos = np.maximum.accumulate(in_pos)
    has_prior_in = (last_in_pos >= grp_start) & (ev_kind == 1)

    in_to_out_gap = np.full(n_ev, np.nan, dtype=np.float64)
    in_to_out_gap[has_prior_in] = (
        ev_ts[has_prior_in] - ev_ts[last_in_pos[has_prior_in]]
    ).astype(np.float64)

    rapid_1h = (has_prior_in & (in_to_out_gap <= 3600.0)).astype(np.int32)

    ev_df = pd.DataFrame(
        {
            "day_idx": ev_day,
            "account": ev_acct,
            "ts_sec": ev_ts,
            "tx_gap": tx_gap,
            "in_to_out_gap": in_to_out_gap,
            "rapid_1h": rapid_1h,
        }
    )
    del ev_day, ev_acct, ev_ts, ev_kind, tx_gap, in_to_out_gap, rapid_1h

    speed = (
        ev_df.groupby(["day_idx", "account"], sort=False)
        .agg(
            first_ts=("ts_sec", "min"),
            last_ts=("ts_sec", "max"),
            min_tx_gap_sec_1d=("tx_gap", "min"),
            min_in_to_out_sec_1d=("in_to_out_gap", "min"),
            mean_in_to_out_sec_1d=("in_to_out_gap", "mean"),
            rapid_turnaround_1h_count_1d=("rapid_1h", "sum"),
        )
        .reset_index()
    )
    speed["tx_span_sec_1d"] = (speed["last_ts"] - speed["first_ts"]).astype("float32")
    speed = speed.drop(columns=["first_ts", "last_ts"])
    for col in ("min_tx_gap_sec_1d", "min_in_to_out_sec_1d", "mean_in_to_out_sec_1d"):
        speed[col] = speed[col].astype("float32")
    speed["rapid_turnaround_1h_count_1d"] = speed["rapid_turnaround_1h_count_1d"].astype("int32")
    return speed


def _compute_new_counterparty_counts(
    day_idx: np.ndarray,
    senders: np.ndarray,
    receivers: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact counts of NEVER-BEFORE-SEEN senders/receivers on day D.

    Causality proof:
      For pair (a, b), min(day_idx) == D holds if and only if (a, b) appeared
      on day D and on NO day < D. Adding future rows (> D) cannot change it.
    """
    edges = pd.DataFrame(
        {
            "day_idx": day_idx,
            "s": senders,
            "r": receivers,
        }
    )
    # First day each directed pair (s -> r) ever occurred
    first_seen = edges.groupby(["s", "r"], sort=False)["day_idx"].min().reset_index()
    del edges

    new_senders = (
        first_seen.groupby(["day_idx", "r"], sort=False)["s"]
        .count()
        .rename("new_senders_1d")
        .reset_index()
        .rename(columns={"r": "account"})
    )
    new_receivers = (
        first_seen.groupby(["day_idx", "s"], sort=False)["r"]
        .count()
        .rename("new_receivers_1d")
        .reset_index()
        .rename(columns={"s": "account"})
    )
    new_senders["new_senders_1d"] = new_senders["new_senders_1d"].astype("int32")
    new_receivers["new_receivers_1d"] = new_receivers["new_receivers_1d"].astype("int32")
    return new_senders, new_receivers


def _compute_reciprocal_7d(
    day_idx: np.ndarray,
    senders: np.ndarray,
    receivers: np.ndarray,
) -> pd.DataFrame:
    """Count counterparties C with both (C->A) on day D and (A->C) in [D-6, D] (or vice versa).

    Strictly past-only: only looks at reverse edges occurring on day <= D.
    """
    # Unique directed edges per day: (day_idx, u, v)
    uniq_edges = pd.DataFrame(
        {"day_idx": day_idx, "u": senders, "v": receivers}
    ).drop_duplicates()

    # For each (v -> u), track the most recent day strictly <= D by joining last 7 days?
    # Clean exact memory-safe trick: group by (u, v) -> sorted list of days, or join on exact pair
    # for offsets 0..6 (at most 7 tiny merges — fast & strictly <= D!).
    # Wait: keep RAM tiny by indexing unique directed edges via hash of (u, v) -> min check via merge!
    # Check both directions: for edge (s->r) on day D, did (r->s) happen on any day in [D-6, D]?
    # We compute for every (day, u, v) the latest prior occurrence of (v->u) in [day-6, day].
    rev_max_by_pair: dict[int, pd.Series] = {}  # unused; vectorized loop below is cleaner
    del rev_max_by_pair

    # Encode (u, v) edge keys? Sort reversed edges once and use merge_asof on day_idx?
    # Wait: merge_asof with by=['u','v'] requires memory proportional to unique edges (<= 9.5M).
    # Even simpler & 100% exact: keep only pairs that appear in BOTH directions globally!
    # Note: filtering to pairs with a reverse edge doesn't leak WHEN it happens because we check
    # rev_day <= day_idx and rev_day >= day_idx - 6!
    u_arr = uniq_edges["u"].to_numpy()
    v_arr = uniq_edges["v"].to_numpy()
    fwd_set = uniq_edges[["u", "v"]].drop_duplicates()
    # Keep only pairs (u, v) that have a reverse partner (v, u) anywhere in the dataset
    bi_pairs = fwd_set.merge(
        fwd_set.rename(columns={"u": "v", "v": "u"}),
        on=["u", "v"],
        how="inner",
    )
    del fwd_set, u_arr, v_arr

    if len(bi_pairs) == 0:
        return pd.DataFrame(
            {"day_idx": np.empty(0, dtype="int16"), "account": np.empty(0, dtype="int64"), "reciprocal_counterparties_7d": np.empty(0, dtype="int32")}
        )

    bi_edges = uniq_edges.merge(bi_pairs, on=["u", "v"], how="inner")
    del uniq_edges, bi_pairs

    # Join each (D, u, v) with reverse occurrences (D_rev, v, u) where D-6 <= D_rev <= D
    matches = bi_edges.merge(
        bi_edges.rename(columns={"u": "v", "v": "u", "day_idx": "rev_day"}),
        on=["u", "v"],
        how="inner",
    )
    del bi_edges
    matches = matches[(matches["rev_day"] <= matches["day_idx"]) & (matches["rev_day"] >= matches["day_idx"] - 6)]
    if len(matches) == 0:
        return pd.DataFrame(
            {"day_idx": np.empty(0, dtype="int16"), "account": np.empty(0, dtype="int64"), "reciprocal_counterparties_7d": np.empty(0, dtype="int32")}
        )

    # Count distinct reciprocal counterparties for both sender (u) and receiver (v)
    side_u = matches[["day_idx", "u", "v"]].rename(columns={"u": "account", "v": "cp"})
    side_v = matches[["day_idx", "v", "u"]].rename(columns={"v": "account", "u": "cp"})
    both = pd.concat([side_u, side_v], ignore_index=True)
    del matches, side_u, side_v

    recip = (
        both.groupby(["day_idx", "account"], sort=False)["cp"]
        .nunique()
        .rename("reciprocal_counterparties_7d")
        .reset_index()
    )
    recip["reciprocal_counterparties_7d"] = recip["reciprocal_counterparties_7d"].astype("int32")
    return recip


def build_features(
    tx_df: pd.DataFrame,
    origin_date: str,
    include_label: bool = False,
) -> pd.DataFrame:
    """Build all strictly past-only features for every (day_idx, account).

    Guarantee: tx_df[LABEL_COL] and tx_df[TYPOLOGY_COL] are NEVER read to
    construct any feature column.
    """
    # Drop typology unconditionally so it can never be touched during feature building
    tx_clean_cols = [
        "timestamp",
        "Sender_account",
        "Receiver_account",
        "Amount",
        "Payment_currency",
        "Received_currency",
        "Sender_bank_location",
        "Receiver_bank_location",
        "Payment_type",
    ]
    if include_label:
        tx_clean_cols.append(LABEL_COL)

    df = tx_df[tx_clean_cols]
    origin = pd.Timestamp(origin_date)
    day_idx = (df["timestamp"].dt.floor("D") - origin).dt.days.astype("int16").to_numpy()
    ts_sec = df["timestamp"].dt.as_unit("s").astype("int64").to_numpy()
    senders = df["Sender_account"].to_numpy()
    receivers = df["Receiver_account"].to_numpy()
    amounts = df["Amount"].to_numpy(dtype=np.float64)

    cross_border = (
        df["Sender_bank_location"].astype(str) != df["Receiver_bank_location"].astype(str)
    ).to_numpy(dtype=np.int8)
    fx_mismatch = (
        df["Payment_currency"].astype(str) != df["Received_currency"].astype(str)
    ).to_numpy(dtype=np.int8)
    pt_str = df["Payment_type"].astype(str)
    cash_dep = (pt_str == "Cash Deposit").to_numpy(dtype=np.int8)
    cash_wdr = (pt_str == "Cash Withdrawal").to_numpy(dtype=np.int8)
    del pt_str

    # 1. Daily incoming & outgoing aggregations
    in_work = pd.DataFrame(
        {
            "day_idx": day_idx,
            "account": receivers,
            "cp": senders,
            "amt": amounts,
            "cb": cross_border,
            "fx": fx_mismatch,
            "cash_dep": cash_dep,
            "cash_wdr": cash_wdr,
        }
    )
    in_spec: dict[str, tuple[str, str]] = {
        "in_tx_1d": ("amt", "count"),
        "in_amt_1d": ("amt", "sum"),
        "max_in_amt_1d": ("amt", "max"),
        "min_in_amt_1d": ("amt", "min"),
        "unique_senders_1d": ("cp", "nunique"),
        "cb_in": ("cb", "sum"),
        "fx_in": ("fx", "sum"),
        "cdep_in": ("cash_dep", "sum"),
        "cwdr_in": ("cash_wdr", "sum"),
    }
    if include_label:
        in_work["lbl"] = df[LABEL_COL].to_numpy(dtype=np.int8)
        in_spec["lbl_in"] = ("lbl", "max")
    in_daily = in_work.groupby(["day_idx", "account"], sort=False).agg(**in_spec).reset_index()
    del in_work

    out_work = pd.DataFrame(
        {
            "day_idx": day_idx,
            "account": senders,
            "cp": receivers,
            "amt": amounts,
            "cb": cross_border,
            "fx": fx_mismatch,
            "cash_dep": cash_dep,
            "cash_wdr": cash_wdr,
        }
    )
    out_spec: dict[str, tuple[str, str]] = {
        "out_tx_1d": ("amt", "count"),
        "out_amt_1d": ("amt", "sum"),
        "max_out_amt_1d": ("amt", "max"),
        "min_out_amt_1d": ("amt", "min"),
        "unique_receivers_1d": ("cp", "nunique"),
        "cb_out": ("cb", "sum"),
        "fx_out": ("fx", "sum"),
        "cdep_out": ("cash_dep", "sum"),
        "cwdr_out": ("cash_wdr", "sum"),
    }
    if include_label:
        out_work["lbl"] = df[LABEL_COL].to_numpy(dtype=np.int8)
        out_spec["lbl_out"] = ("lbl", "max")
    out_daily = out_work.groupby(["day_idx", "account"], sort=False).agg(**out_spec).reset_index()
    del out_work, cross_border, fx_mismatch, cash_dep, cash_wdr, amounts

    daily = in_daily.merge(out_daily, on=["day_idx", "account"], how="outer")
    del in_daily, out_daily

    # Fill missing incoming/outgoing sides cleanly
    int_fill_zero = [
        "in_tx_1d", "out_tx_1d", "unique_senders_1d", "unique_receivers_1d",
        "cb_in", "cb_out", "fx_in", "fx_out",
        "cdep_in", "cdep_out", "cwdr_in", "cwdr_out",
    ]
    for col in int_fill_zero:
        daily[col] = daily[col].fillna(0).astype("int32")

    for col in ("in_amt_1d", "out_amt_1d", "max_in_amt_1d", "max_out_amt_1d"):
        daily[col] = daily[col].fillna(0.0).astype("float64")

    # Min amount across active sides (avoid filling inactive side with 0!)
    min_in = daily["min_in_amt_1d"].fillna(np.inf).to_numpy()
    min_out = daily["min_out_amt_1d"].fillna(np.inf).to_numpy()
    daily["min_tx_amt_1d"] = np.minimum(min_in, min_out).astype("float32")
    daily["max_tx_amt_1d"] = np.maximum(
        daily["max_in_amt_1d"].to_numpy(), daily["max_out_amt_1d"].to_numpy()
    ).astype("float32")
    daily = daily.drop(columns=["min_in_amt_1d", "min_out_amt_1d"])

    if include_label:
        lbl_in = daily["lbl_in"].fillna(0).astype("int8").to_numpy()
        lbl_out = daily["lbl_out"].fillna(0).astype("int8").to_numpy()
        daily[LABEL_COL] = np.maximum(lbl_in, lbl_out).astype("int8")
        daily = daily.drop(columns=["lbl_in", "lbl_out"])

    # Derived day-D volume, amount, channel, and fan features
    daily["total_tx_1d"] = (daily["in_tx_1d"] + daily["out_tx_1d"]).astype("int32")
    daily["total_amt_1d"] = (daily["in_amt_1d"] + daily["out_amt_1d"]).astype("float64")
    daily["net_flow_1d"] = (daily["in_amt_1d"] - daily["out_amt_1d"]).astype("float32")
    daily["mean_in_amt_1d"] = np.where(
        daily["in_tx_1d"] > 0, daily["in_amt_1d"] / np.maximum(daily["in_tx_1d"], 1), 0.0
    ).astype("float32")
    daily["mean_out_amt_1d"] = np.where(
        daily["out_tx_1d"] > 0, daily["out_amt_1d"] / np.maximum(daily["out_tx_1d"], 1), 0.0
    ).astype("float32")

    daily["cross_border_tx_1d"] = (daily["cb_in"] + daily["cb_out"]).astype("int32")
    daily["fx_mismatch_tx_1d"] = (daily["fx_in"] + daily["fx_out"]).astype("int32")
    daily["cash_deposit_tx_1d"] = (daily["cdep_in"] + daily["cdep_out"]).astype("int32")
    daily["cash_withdrawal_tx_1d"] = (daily["cwdr_in"] + daily["cwdr_out"]).astype("int32")
    daily = daily.drop(columns=["cb_in", "cb_out", "fx_in", "fx_out", "cdep_in", "cdep_out", "cwdr_in", "cwdr_out"])

    tot_tx_f = np.maximum(daily["total_tx_1d"].to_numpy(dtype=np.float64), 1.0)
    daily["cross_border_ratio_1d"] = (daily["cross_border_tx_1d"] / tot_tx_f).astype("float32")
    daily["fx_mismatch_ratio_1d"] = (daily["fx_mismatch_tx_1d"] / tot_tx_f).astype("float32")
    daily["cash_tx_ratio_1d"] = (
        (daily["cash_deposit_tx_1d"] + daily["cash_withdrawal_tx_1d"]) / tot_tx_f
    ).astype("float32")

    daily["fan_in_out_diff_1d"] = (
        daily["unique_senders_1d"] - daily["unique_receivers_1d"]
    ).astype("int32")
    daily["fan_ratio_1d"] = (
        (daily["unique_senders_1d"].to_numpy(dtype=np.float64) + 1.0)
        / (daily["unique_receivers_1d"].to_numpy(dtype=np.float64) + 1.0)
    ).astype("float32")

    both_1d = (daily["in_tx_1d"] > 0) & (daily["out_tx_1d"] > 0)
    min_io_1d = np.minimum(daily["in_amt_1d"].to_numpy(), daily["out_amt_1d"].to_numpy())
    max_io_1d = np.maximum(daily["in_amt_1d"].to_numpy(), daily["out_amt_1d"].to_numpy())
    daily["passthrough_ratio_1d"] = np.where(
        both_1d.to_numpy(), min_io_1d / np.maximum(max_io_1d, 1e-9), 0.0
    ).astype("float32")
    daily["is_relay_1d"] = both_1d.astype("int8")

    # 2. Exact new-counterparty counts (strictly first-seen <= D)
    new_senders, new_receivers = _compute_new_counterparty_counts(day_idx, senders, receivers)
    daily = daily.merge(new_senders, on=["day_idx", "account"], how="left")
    daily = daily.merge(new_receivers, on=["day_idx", "account"], how="left")
    del new_senders, new_receivers
    daily["new_senders_1d"] = daily["new_senders_1d"].fillna(0).astype("int32")
    daily["new_receivers_1d"] = daily["new_receivers_1d"].fillna(0).astype("int32")
    daily["new_sender_ratio_1d"] = np.where(
        daily["unique_senders_1d"] > 0,
        daily["new_senders_1d"] / np.maximum(daily["unique_senders_1d"], 1),
        0.0,
    ).astype("float32")
    daily["new_receiver_ratio_1d"] = np.where(
        daily["unique_receivers_1d"] > 0,
        daily["new_receivers_1d"] / np.maximum(daily["unique_receivers_1d"], 1),
        0.0,
    ).astype("float32")

    # 3. Exact speed & turnaround features (strictly past-only <= end of day D)
    speed_df = _compute_speed_features(day_idx, ts_sec, senders, receivers)
    daily = daily.merge(speed_df, on=["day_idx", "account"], how="left")
    del speed_df, ts_sec
    daily["rapid_turnaround_1h_count_1d"] = daily["rapid_turnaround_1h_count_1d"].fillna(0).astype("int32")
    daily["tx_span_sec_1d"] = daily["tx_span_sec_1d"].fillna(0.0).astype("float32")
    daily["tx_per_hour_1d"] = (
        daily["total_tx_1d"].to_numpy(dtype=np.float64)
        / np.maximum(daily["tx_span_sec_1d"].to_numpy(dtype=np.float64) / 3600.0, 1.0)
    ).astype("float32")

    # 4. Rolling 7d / 30d & burst features (exact calendar-day windows!)
    daily = daily.sort_values(["account", "day_idx"], kind="mergesort").reset_index(drop=True)
    acct_ids, _ = pd.factorize(daily["account"], sort=False)
    acct_ids = acct_ids.astype(np.int64)
    d_arr = daily["day_idx"].to_numpy(dtype=np.int64)
    max_day = int(d_arr.max()) if len(d_arr) > 0 else 0
    stride = max_day + 40  # strictly larger than max_day + 30 window
    keys = acct_ids * stride + d_arr
    ones = np.ones(len(daily), dtype=np.float64)

    # Inclusive [D-6, D] and [D-29, D]
    daily["sum_unique_senders_7d"] = _rolling_sum_calendar(keys, daily["unique_senders_1d"].to_numpy(), 7, False).astype("int32")
    daily["sum_unique_receivers_7d"] = _rolling_sum_calendar(keys, daily["unique_receivers_1d"].to_numpy(), 7, False).astype("int32")
    daily["in_tx_7d"] = _rolling_sum_calendar(keys, daily["in_tx_1d"].to_numpy(), 7, False).astype("int32")
    daily["out_tx_7d"] = _rolling_sum_calendar(keys, daily["out_tx_1d"].to_numpy(), 7, False).astype("int32")
    daily["total_tx_7d"] = (daily["in_tx_7d"] + daily["out_tx_7d"]).astype("int32")
    daily["in_amt_7d"] = _rolling_sum_calendar(keys, daily["in_amt_1d"].to_numpy(), 7, False).astype("float32")
    daily["out_amt_7d"] = _rolling_sum_calendar(keys, daily["out_amt_1d"].to_numpy(), 7, False).astype("float32")
    daily["active_days_7d"] = _rolling_sum_calendar(keys, ones, 7, False).astype("int16")
    daily["active_days_30d"] = _rolling_sum_calendar(keys, ones, 30, False).astype("int16")

    both_7d = (daily["in_tx_7d"] > 0) & (daily["out_tx_7d"] > 0)
    min_io_7d = np.minimum(daily["in_amt_7d"].to_numpy(), daily["out_amt_7d"].to_numpy())
    max_io_7d = np.maximum(daily["in_amt_7d"].to_numpy(), daily["out_amt_7d"].to_numpy())
    daily["passthrough_ratio_7d"] = np.where(
        both_7d.to_numpy(), min_io_7d / np.maximum(max_io_7d, 1e-9), 0.0
    ).astype("float32")
    daily["is_relay_7d"] = both_7d.astype("int8")

    # Strictly prior [< D] for burst & dormancy features
    prev_tx_7d = _rolling_sum_calendar(keys, daily["total_tx_1d"].to_numpy(), 7, True)
    prev_amt_7d = _rolling_sum_calendar(keys, daily["total_amt_1d"].to_numpy(), 7, True)
    prev_days_7d = _rolling_sum_calendar(keys, ones, 7, True)

    prev_tx_30d = _rolling_sum_calendar(keys, daily["total_tx_1d"].to_numpy(), 30, True)
    prev_amt_30d = _rolling_sum_calendar(keys, daily["total_amt_1d"].to_numpy(), 30, True)
    prev_days_30d = _rolling_sum_calendar(keys, ones, 30, True)

    past_in_cum = _prior_expanding_sum(acct_ids, daily["in_tx_1d"].to_numpy())
    past_out_cum = _prior_expanding_sum(acct_ids, daily["out_tx_1d"].to_numpy())
    past_max_amt = _prior_expanding_max(acct_ids, daily["max_tx_amt_1d"].to_numpy())

    daily["past_in_tx_cum"] = past_in_cum.astype("int32")
    daily["past_out_tx_cum"] = past_out_cum.astype("int32")
    daily["is_first_active_day"] = ((past_in_cum + past_out_cum) == 0).astype("int8")

    # Days since previous active day (NaN on very first observed day)
    days_since = np.full(len(daily), np.nan, dtype=np.float32)
    same_acct_prev = np.empty(len(daily), dtype=bool)
    same_acct_prev[0] = False
    same_acct_prev[1:] = acct_ids[1:] == acct_ids[:-1]
    days_since[1:] = np.where(same_acct_prev[1:], (d_arr[1:] - d_arr[:-1]).astype(np.float32), np.nan)
    daily["days_since_prev_active"] = days_since

    mean_tx_prev_7d = prev_tx_7d / np.maximum(prev_days_7d, 1.0)
    mean_amt_prev_7d = prev_amt_7d / np.maximum(prev_days_7d, 1.0)
    mean_tx_prev_30d = prev_tx_30d / np.maximum(prev_days_30d, 1.0)
    mean_amt_prev_30d = prev_amt_30d / np.maximum(prev_days_30d, 1.0)

    daily["tx_burst_ratio_vs_7d"] = (daily["total_tx_1d"].to_numpy() / (mean_tx_prev_7d + 1.0)).astype("float32")
    daily["amt_burst_ratio_vs_7d"] = (daily["total_amt_1d"].to_numpy() / (mean_amt_prev_7d + 100.0)).astype("float32")
    daily["tx_burst_ratio_vs_30d"] = (daily["total_tx_1d"].to_numpy() / (mean_tx_prev_30d + 1.0)).astype("float32")
    daily["amt_burst_ratio_vs_30d"] = (daily["total_amt_1d"].to_numpy() / (mean_amt_prev_30d + 100.0)).astype("float32")
    daily["amt_vs_past_max_ratio"] = (daily["max_tx_amt_1d"].to_numpy() / (past_max_amt + 100.0)).astype("float32")

    del acct_ids, keys, d_arr, ones, prev_tx_7d, prev_amt_7d, prev_days_7d
    del prev_tx_30d, prev_amt_30d, prev_days_30d, past_in_cum, past_out_cum, past_max_amt

    # 5. Layering / 2-hop upstream & downstream signals (strictly <= end of day D!)
    # Unique directed edges per day
    edge_days = pd.DataFrame({"day_idx": day_idx, "s": senders, "r": receivers}).drop_duplicates()

    node_lookup = daily[
        [
            "day_idx",
            "account",
            "is_relay_7d",
            "sum_unique_senders_7d",
            "sum_unique_receivers_7d",
            "passthrough_ratio_1d",
            "out_tx_7d",
        ]
    ]

    # Upstream: for every sender S paying account A on day D, look up S's state on day D (<= D!)
    up = edge_days.merge(
        node_lookup.rename(
            columns={
                "account": "s",
                "is_relay_7d": "s_relay_7d",
                "sum_unique_senders_7d": "s_in_deg_7d",
                "passthrough_ratio_1d": "s_pt_1d",
            }
        )[["day_idx", "s", "s_relay_7d", "s_in_deg_7d", "s_pt_1d"]],
        on=["day_idx", "s"],
        how="left",
    )
    up_agg = (
        up.groupby(["day_idx", "r"], sort=False)
        .agg(
            upstream_relay_senders_1d=("s_relay_7d", "sum"),
            upstream_max_in_deg_7d=("s_in_deg_7d", "max"),
            upstream_mean_passthrough_1d=("s_pt_1d", "mean"),
        )
        .reset_index()
        .rename(columns={"r": "account"})
    )
    del up

    # Downstream: for every receiver R paid by account A on day D, look up R's state on day D (<= D!)
    dn = edge_days.merge(
        node_lookup.rename(
            columns={
                "account": "r",
                "out_tx_7d": "r_out_tx_7d",
                "sum_unique_receivers_7d": "r_out_deg_7d",
            }
        )[["day_idx", "r", "r_out_tx_7d", "r_out_deg_7d"]],
        on=["day_idx", "r"],
        how="left",
    )
    dn["r_is_sender_7d"] = (dn["r_out_tx_7d"].fillna(0) > 0).astype("int32")
    dn_agg = (
        dn.groupby(["day_idx", "s"], sort=False)
        .agg(
            downstream_senders_count_1d=("r_is_sender_7d", "sum"),
            downstream_max_out_deg_7d=("r_out_deg_7d", "max"),
        )
        .reset_index()
        .rename(columns={"s": "account"})
    )
    del dn, edge_days, node_lookup

    daily = daily.merge(up_agg, on=["day_idx", "account"], how="left")
    daily = daily.merge(dn_agg, on=["day_idx", "account"], how="left")
    del up_agg, dn_agg

    daily["upstream_relay_senders_1d"] = daily["upstream_relay_senders_1d"].fillna(0).astype("int32")
    daily["upstream_max_in_deg_7d"] = daily["upstream_max_in_deg_7d"].fillna(0).astype("int32")
    daily["upstream_mean_passthrough_1d"] = daily["upstream_mean_passthrough_1d"].fillna(0.0).astype("float32")
    daily["downstream_senders_count_1d"] = daily["downstream_senders_count_1d"].fillna(0).astype("int32")
    daily["downstream_max_out_deg_7d"] = daily["downstream_max_out_deg_7d"].fillna(0).astype("int32")

    # 6. Reciprocal / ping-pong counterparties inside past 7 days (<= end of day D)
    recip_df = _compute_reciprocal_7d(day_idx, senders, receivers)
    daily = daily.merge(recip_df, on=["day_idx", "account"], how="left")
    del recip_df
    daily["reciprocal_counterparties_7d"] = daily["reciprocal_counterparties_7d"].fillna(0).astype("int32")

    # Downcast remaining float64 amounts to float32 to keep RAM small
    for col in ("in_amt_1d", "out_amt_1d", "total_amt_1d"):
        daily[col] = daily[col].astype("float32")

    ordered_cols = ["day_idx", "account"] + FEATURE_COLUMNS
    if include_label:
        ordered_cols.append(LABEL_COL)
    return daily[ordered_cols].sort_values(["day_idx", "account"], kind="mergesort").reset_index(drop=True)


def build_positive_typology_map(tx_df: pd.DataFrame, origin_date: str) -> pd.DataFrame:
    """Save a tiny lookup mapping positive (day_idx, account) -> typology names.

    Stored separately from the feature matrix so Laundering_type can NEVER
    be passed to a model — used strictly for Phase 5 evaluation by typology
    and held-out typology testing.
    """
    susp = tx_df.loc[tx_df[LABEL_COL] == 1, ["timestamp", "Sender_account", "Receiver_account", TYPOLOGY_COL]]
    origin = pd.Timestamp(origin_date)
    day_idx = (susp["timestamp"].dt.floor("D") - origin).dt.days.astype("int16").to_numpy()
    t = susp[TYPOLOGY_COL].astype(str).to_numpy()

    s_df = pd.DataFrame({"day_idx": day_idx, "account": susp["Sender_account"].to_numpy(), TYPOLOGY_COL: t, "role": "sender"})
    r_df = pd.DataFrame({"day_idx": day_idx, "account": susp["Receiver_account"].to_numpy(), TYPOLOGY_COL: t, "role": "receiver"})
    both = pd.concat([s_df, r_df], ignore_index=True).drop_duplicates(["day_idx", "account", TYPOLOGY_COL])
    return both[["day_idx", "account", TYPOLOGY_COL]].sort_values(["day_idx", "account"]).reset_index(drop=True)


def run_phase3(
    parquet_path: Path = PROCESSED_PARQUET_PATH,
    out_features_path: Path = FEATURES_PARQUET_PATH,
    out_typology_map_path: Path = POSITIVE_TYPOLOGY_MAP_PATH,
    report_dir: Path = PHASE3_REPORT_DIR,
) -> dict[str, Any]:
    """Run full Phase 3 feature build on all 9.5M transactions and save Parquet."""
    t0 = time.perf_counter()
    report_dir.mkdir(parents=True, exist_ok=True)
    out_features_path.parent.mkdir(parents=True, exist_ok=True)

    split = TimeSplit.load(SPLIT_FILE)
    tx_df = load_transactions(parquet_path, as_categorical=True)

    # Save separate positive typology map for Phase 5 evaluation
    pos_typo = build_positive_typology_map(tx_df, split.origin_date)
    pos_typo.to_parquet(out_typology_map_path, index=False, compression="zstd")
    n_pos_typo_pairs = int(len(pos_typo))
    del pos_typo

    # Build strictly past-only features
    feat_df = build_features(tx_df, origin_date=split.origin_date, include_label=True)
    del tx_df

    # Safety assertions before saving
    assert not FORBIDDEN_MODEL_INPUTS.intersection(FEATURE_COLUMNS)
    assert len(feat_df) > 0

    feat_df.to_parquet(out_features_path, index=False, compression="zstd")

    elapsed = time.perf_counter() - t0
    ram_mb = float(feat_df.memory_usage(deep=True).sum() / (1024**2))
    disk_mb = float(out_features_path.stat().st_size / (1024**2))

    # Feature health summary (computed on TRAIN split only so we never peek at test!)
    train_mask = split.split_day_mask(feat_df["day_idx"].to_numpy(), "train")
    train_df = feat_df.loc[train_mask]
    null_counts = {col: int(train_df[col].isna().sum()) for col in FEATURE_COLUMNS if train_df[col].isna().any()}
    nonzero_rates = {
        col: round(100.0 * float((train_df[col].fillna(0) != 0).mean()), 2)
        for col in FEATURE_COLUMNS
    }
    medians = {
        col: round(float(train_df[col].median()), 4)
        for col in FEATURE_COLUMNS
    }

    summary = {
        "rows": int(len(feat_df)),
        "positive_account_days": int(feat_df[LABEL_COL].sum()),
        "num_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "features_parquet_path": str(out_features_path),
        "features_parquet_mb": round(disk_mb, 2),
        "features_ram_mb": round(ram_mb, 2),
        "positive_typology_pairs": n_pos_typo_pairs,
        "elapsed_seconds": round(elapsed, 2),
        "train_only_null_counts": null_counts,
        "train_only_nonzero_pct": nonzero_rates,
        "train_only_medians": medians,
    }
    (report_dir / "feature_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    s = run_phase3()
    print("=== PHASE 3 FEATURE BUILD COMPLETE ===")
    print(f"Account-days: {s['rows']:,} | Positive: {s['positive_account_days']:,} | Features: {s['num_features']}")
    print(f"Disk size (zstd Parquet): {s['features_parquet_mb']:.2f} MB | In-memory DataFrame: {s['features_ram_mb']:.1f} MB")
    print(f"Positive typology lookup rows: {s['positive_typology_pairs']:,}")
    print(f"Elapsed: {s['elapsed_seconds']}s")
    print(f"Train-only NaN columns (expected for first-day / no-prior-in gaps): {s['train_only_null_counts']}")


if __name__ == "__main__":
    main()
