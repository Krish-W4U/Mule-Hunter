"""Tests for Phase 2 chronological split, shared metrics, and rule baseline causality."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import LABEL_COL, TYPOLOGY_COL
from src.metrics import evaluate_account_day_ranking, evaluate_binary_rule
from src.rule_baseline import (
    RULE_FEATURE_COLUMNS,
    build_daily_account_stats,
    score_rule_baseline,
)
from src.splits import SPLIT_FILE, TimeSplit, compute_time_split


def _make_sample_tx() -> pd.DataFrame:
    rows = [
        # Day 0: account 200 receives from 101 and 102, sends back out to 301 (classic mule)
        ("2022-10-07 09:00:00", 101, 200, 1000.0, "UK pounds", "UK pounds", "UK", "UK", "ACH", 0, "Normal_Fan_In"),
        ("2022-10-07 09:10:00", 102, 200, 1000.0, "UK pounds", "UK pounds", "UK", "UK", "ACH", 1, "Fan_In"),
        ("2022-10-07 09:20:00", 200, 301, 1950.0, "UK pounds", "Dirham", "UK", "UAE", "Cross-border", 1, "Layered_Fan_Out"),
        # Day 0: account 400 only receives once (normal)
        ("2022-10-07 10:00:00", 103, 400, 200.0, "UK pounds", "UK pounds", "UK", "UK", "Debit card", 0, "Normal_Small_Fan_Out"),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "Sender_account",
            "Receiver_account",
            "Amount",
            "Payment_currency",
            "Received_currency",
            "Sender_bank_location",
            "Receiver_bank_location",
            "Payment_type",
            LABEL_COL,
            TYPOLOGY_COL,
        ],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def test_time_split_is_strictly_chronological_and_disjoint() -> None:
    dates = pd.date_range("2022-01-01", periods=100, freq="D")
    split = compute_time_split(pd.Series(dates), train_frac=0.70, val_frac=0.15)
    assert split.train_days == 70
    assert split.val_days == 15
    assert split.test_days == 15
    assert pd.Timestamp(split.train_end) < pd.Timestamp(split.val_start)
    assert pd.Timestamp(split.val_end) < pd.Timestamp(split.test_start)


def test_rule_baseline_ignores_future_transactions() -> None:
    """Proves strict past-only behavior: adding future Day 1 transactions must NOT change Day 0 scores."""
    base_tx = _make_sample_tx()
    daily_base = build_daily_account_stats(base_tx, origin_date="2022-10-07", include_label=True)
    scores_base = score_rule_baseline(daily_base[RULE_FEATURE_COLUMNS])
    day0_base = daily_base.assign(
        binary=scores_base["binary_flag"],
        combined=scores_base["combined_score"],
    ).sort_values("account").reset_index(drop=True)

    # Inject extreme future activity on Day 1 touching the exact same accounts
    future_tx = pd.DataFrame(
        [
            ("2022-10-08 08:00:00", 999, 400, 500000.0, "UK pounds", "Naira", "UK", "Nigeria", "Cross-border", 1, "Single_large"),
            ("2022-10-08 08:05:00", 400, 888, 499000.0, "UK pounds", "Naira", "UK", "Nigeria", "Cross-border", 1, "Deposit-Send"),
            ("2022-10-08 08:10:00", 998, 400, 500000.0, "UK pounds", "Naira", "UK", "Nigeria", "Cash Deposit", 1, "Smurfing"),
        ],
        columns=base_tx.columns,
    )
    future_tx["timestamp"] = pd.to_datetime(future_tx["timestamp"])
    extended = pd.concat([base_tx, future_tx], ignore_index=True)

    daily_ext = build_daily_account_stats(extended, origin_date="2022-10-07", include_label=True)
    scores_ext = score_rule_baseline(daily_ext[RULE_FEATURE_COLUMNS])
    day0_ext = (
        daily_ext.assign(
            binary=scores_ext["binary_flag"],
            combined=scores_ext["combined_score"],
        )
        .query("day_idx == 0")
        .sort_values("account")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(day0_base, day0_ext)


def test_rule_scorer_rejects_forbidden_columns() -> None:
    tx = _make_sample_tx()
    daily = build_daily_account_stats(tx, origin_date="2022-10-07", include_label=True)
    with pytest.raises(ValueError, match="Forbidden columns"):
        score_rule_baseline(daily)
    with pytest.raises(ValueError, match="Forbidden columns"):
        bad = daily[RULE_FEATURE_COLUMNS].copy()
        bad[TYPOLOGY_COL] = "Normal_Fan_In"
        score_rule_baseline(bad)


def test_account_day_label_and_metrics_math() -> None:
    tx = _make_sample_tx()
    daily = build_daily_account_stats(tx, origin_date="2022-10-07", include_label=True)
    label_map = dict(zip(daily["account"], daily[LABEL_COL]))
    # 102 (sender of susp tx), 200 (receiver & sender of susp tx), 301 (receiver of susp tx) are positive
    assert label_map == {101: 0, 102: 1, 103: 0, 200: 1, 301: 1, 400: 0}

    # Hand-checked metrics
    days = np.array([0, 0, 0, 0, 1, 1])
    y = np.array([1, 0, 1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.6])
    res = evaluate_account_day_ranking(days, y, scores, k_list=[1, 2])
    # Top 1 per day: day 0 catches 1/2 (0.5), day 1 catches 1/1 (1.0) -> mean 0.75, pooled 2/3
    assert res["at_k"]["top_1"]["mean_daily_recall"] == 0.75
    assert res["at_k"]["top_1"]["true_catches"] == 2
    assert res["at_k"]["top_1"]["false_alarms"] == 0
    assert res["at_k"]["top_1"]["false_alarms_per_true_catch"] == 0.0
    # Top 2 per day: day 0 catches 1/2 (0.5), day 1 catches 1/1 (1.0), 2 catches & 2 false alarms -> FA/catch = 1.0
    assert res["at_k"]["top_2"]["false_alarms_per_true_catch"] == 1.0

    br = evaluate_binary_rule(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert br["true_catches"] == 1
    assert br["false_alarms"] == 1
    assert br["recall"] == 0.5
    assert br["false_alarms_per_true_catch"] == 1.0


@pytest.mark.skipif(not SPLIT_FILE.exists(), reason="Phase 2 split not saved yet")
def test_saved_split_matches_full_dataset() -> None:
    split = TimeSplit.load(SPLIT_FILE)
    assert split.train_days + split.val_days + split.test_days == split.total_days
    assert split.total_days == 321
    assert pd.Timestamp(split.train_end) < pd.Timestamp(split.val_start)
    assert pd.Timestamp(split.val_end) < pd.Timestamp(split.test_start)
