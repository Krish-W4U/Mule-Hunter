"""Tests proving Phase 3 features have ZERO future leakage and exact domain behavior."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FORBIDDEN_MODEL_INPUTS, LABEL_COL, TYPOLOGY_COL
from src.features import (
    FEATURE_COLUMNS,
    FEATURES_PARQUET_PATH,
    _rolling_sum_calendar,
    build_features,
)


def _make_multiday_tx() -> pd.DataFrame:
    rows = [
        # Day 0 (2022-10-07): 100 -> 200 (1000) then 200 -> 300 (950) 30 min later (rapid relay!)
        ("2022-10-07 09:00:00", 100, 200, 1000.0, "UK pounds", "UK pounds", "UK", "UK", "ACH", 0, "Normal_Fan_In"),
        ("2022-10-07 09:30:00", 200, 300, 950.0, "UK pounds", "Dirham", "UK", "UAE", "Cross-border", 1, "Deposit-Send"),
        # Day 0: 400 -> 100 (200) creates a chain 400 -> 100 -> 200 -> 300
        ("2022-10-07 08:45:00", 400, 100, 200.0, "UK pounds", "UK pounds", "UK", "UK", "Cash Deposit", 0, "Normal_Cash_Deposits"),
        # Day 2 (2022-10-09): 100 pays 200 AGAIN (repeat sender) + 500 pays 200 (new sender) + 300 pays 200 (reciprocal!)
        ("2022-10-09 10:00:00", 100, 200, 300.0, "UK pounds", "UK pounds", "UK", "UK", "ACH", 0, "Normal_Mutual"),
        ("2022-10-09 10:15:00", 500, 200, 5000.0, "UK pounds", "UK pounds", "UK", "UK", "ACH", 1, "Fan_In"),
        ("2022-10-09 10:20:00", 300, 200, 400.0, "UK pounds", "UK pounds", "UK", "UK", "ACH", 0, "Normal_Mutual"),
        # Day 12 (2022-10-19): 10 days after Day 2 (outside 7d window, inside 30d window!)
        ("2022-10-19 11:00:00", 200, 600, 100.0, "UK pounds", "UK pounds", "UK", "UK", "Debit card", 0, "Normal_Small_Fan_Out"),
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


def test_no_forbidden_columns_in_feature_list() -> None:
    assert not FORBIDDEN_MODEL_INPUTS.intersection(FEATURE_COLUMNS)
    assert "account" not in FEATURE_COLUMNS
    assert "day_idx" not in FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))


def test_strict_past_only_future_perturbation_proof() -> None:
    """PROVES ZERO FUTURE LEAKAGE across every single feature column!

    If we mutate/add wild transactions on Day 3+ (after Day 2), EVERY feature
    on Days 0, 1, and 2 must remain bit-for-bit identical!
    """
    base_tx = _make_multiday_tx()
    cutoff_tx = base_tx[base_tx["timestamp"] < "2022-10-10"].copy()

    # Add extreme future transactions touching ALL the exact same accounts (including reverse edges!)
    wild_future = pd.DataFrame(
        [
            ("2022-10-10 00:00:01", 200, 100, 9999999.0, "UK pounds", "Naira", "UK", "Nigeria", "Cross-border", 1, "Cycle"),
            ("2022-10-10 00:00:02", 300, 200, 8888888.0, "UK pounds", "Dirham", "UK", "UAE", "Cross-border", 1, "Single_large"),
            ("2022-10-10 00:00:03", 200, 400, 7777777.0, "UK pounds", "UK pounds", "UK", "UK", "Cash Withdrawal", 1, "Cash_Withdrawal"),
            ("2022-10-11 12:00:00", 600, 500, 500000.0, "UK pounds", "UK pounds", "UK", "UK", "ACH", 1, "Layered_Fan_Out"),
        ],
        columns=base_tx.columns,
    )
    wild_future["timestamp"] = pd.to_datetime(wild_future["timestamp"])
    extended_tx = pd.concat([cutoff_tx, wild_future], ignore_index=True)

    f_base = build_features(cutoff_tx, origin_date="2022-10-07", include_label=True)
    f_ext = build_features(extended_tx, origin_date="2022-10-07", include_label=True)
    f_ext_cut = f_ext[f_ext["day_idx"] <= 2].reset_index(drop=True)

    pd.testing.assert_frame_equal(f_base, f_ext_cut, check_exact=False, rtol=1e-6, atol=1e-6)


def test_features_ignore_label_and_typology_values() -> None:
    """Flipping every label and typology must leave every single feature unchanged."""
    tx_a = _make_multiday_tx()
    tx_b = tx_a.copy()
    tx_b[LABEL_COL] = 1 - tx_b[LABEL_COL]
    tx_b[TYPOLOGY_COL] = "FAKE_TYPOLOGY"

    fa = build_features(tx_a, origin_date="2022-10-07", include_label=False)
    fb = build_features(tx_b, origin_date="2022-10-07", include_label=False)
    pd.testing.assert_frame_equal(fa, fb)


def test_feature_values_hand_checked() -> None:
    """Verify exact speed, new-counterparty, burst, window, and layering math."""
    tx = _make_multiday_tx()
    f = build_features(tx, origin_date="2022-10-07", include_label=True)

    # Account 200 on Day 0: received 1000 from 100 at 09:00, sent 950 to 300 at 09:30 (1800s gap!)
    r0 = f[(f["day_idx"] == 0) & (f["account"] == 200)].iloc[0]
    assert r0["in_tx_1d"] == 1 and r0["out_tx_1d"] == 1
    assert r0["min_in_to_out_sec_1d"] == pytest.approx(1800.0)
    assert r0["rapid_turnaround_1h_count_1d"] == 1
    assert r0["passthrough_ratio_1d"] == pytest.approx(0.95)
    assert r0["is_first_active_day"] == 1
    assert r0["is_relay_1d"] == 1
    # Upstream: sender 100 also received from 400 on Day 0 -> 100 is a relay!
    assert r0["upstream_relay_senders_1d"] == 1
    assert r0["new_senders_1d"] == 1 and r0["new_receivers_1d"] == 1

    # Account 200 on Day 2: 100 is repeat sender, 500 & 300 are NEW senders; 300 is reciprocal (200->300 on Day 0!)
    r2 = f[(f["day_idx"] == 2) & (f["account"] == 200)].iloc[0]
    assert r2["unique_senders_1d"] == 3
    assert r2["new_senders_1d"] == 2  # 500 and 300 are new; 100 already seen on Day 0
    assert r2["reciprocal_counterparties_7d"] == 1  # 300
    assert r2["days_since_prev_active"] == pytest.approx(2.0)
    assert r2["is_first_active_day"] == 0
    assert r2["past_in_tx_cum"] == 1 and r2["past_out_tx_cum"] == 1

    # Account 200 on Day 12: outside 7d window, inside 30d window!
    r12 = f[(f["day_idx"] == 12) & (f["account"] == 200)].iloc[0]
    assert r12["active_days_7d"] == 1  # only Day 12 itself
    assert r12["active_days_30d"] == 3  # Days 0, 2, 12
    assert r12["days_since_prev_active"] == pytest.approx(10.0)


def test_calendar_rolling_sum_helper() -> None:
    # Account 0 active on days [0, 1, 10], account 1 active on day [0]
    stride = 100
    keys = np.array([0 * stride + 0, 0 * stride + 1, 0 * stride + 10, 1 * stride + 0])
    vals = np.array([1.0, 2.0, 5.0, 9.0])
    inc7 = _rolling_sum_calendar(keys, vals, window_days=7, strictly_prior=False)
    pri7 = _rolling_sum_calendar(keys, vals, window_days=7, strictly_prior=True)
    np.testing.assert_allclose(inc7, [1.0, 3.0, 5.0, 9.0])
    np.testing.assert_allclose(pri7, [0.0, 1.0, 0.0, 0.0])


@pytest.mark.skipif(not FEATURES_PARQUET_PATH.exists(), reason="Full feature Parquet not built yet")
def test_full_features_parquet_integrity() -> None:
    cols = ["day_idx", "account", LABEL_COL] + FEATURE_COLUMNS[:5]
    df = pd.read_parquet(FEATURES_PARQUET_PATH, columns=cols)
    assert len(df) == 8_175_099
    assert int(df[LABEL_COL].sum()) == 18_094
    assert df["account"].isna().sum() == 0
    assert df["day_idx"].isna().sum() == 0
