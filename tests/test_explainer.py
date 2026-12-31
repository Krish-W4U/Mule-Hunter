"""Tests for Phase 6 SHAP plain-English explanations and compact alert artifacts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.explainer import (
    ALERT_EDGES_PATH,
    ALERTS_WITH_SHAP_PATH,
    PHASE6_REPORT_DIR,
    explain_feature_reason,
    format_alert_explanation,
)
from src.features import FEATURE_COLUMNS


def test_every_feature_has_plain_english_reason_including_nan() -> None:
    for feat in FEATURE_COLUMNS:
        msg_pos = explain_feature_reason(feat, 3.0, 0.85)
        msg_neg = explain_feature_reason(feat, 0.0, -0.42)
        msg_nan = explain_feature_reason(feat, float("nan"), 0.15)
        assert isinstance(msg_pos, str) and len(msg_pos) > 10 and "pushes risk up" in msg_pos
        assert isinstance(msg_neg, str) and len(msg_neg) > 10 and "lowers risk" in msg_neg
        assert isinstance(msg_nan, str) and len(msg_nan) > 10


def test_format_alert_explanation_orders_top_up_and_down() -> None:
    vals = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
    sv = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
    i_new = FEATURE_COLUMNS.index("new_senders_1d")
    i_cash = FEATURE_COLUMNS.index("cash_deposit_tx_1d")
    i_hist = FEATURE_COLUMNS.index("past_in_tx_cum")
    vals[i_new], sv[i_new] = 5.0, 2.1
    vals[i_cash], sv[i_cash] = 2.0, 1.4
    vals[i_hist], sv[i_hist] = 120.0, -1.8

    out = format_alert_explanation(vals, sv, FEATURE_COLUMNS, top_up=3, top_down=2)
    assert out["top_reasons_up"][0]["feature"] == "new_senders_1d"
    assert out["top_reasons_up"][1]["feature"] == "cash_deposit_tx_1d"
    assert out["top_reasons_down"][0]["feature"] == "past_in_tx_cum"
    assert "brand-new senders" in out["summary_reason"]


@pytest.mark.skipif(not ALERTS_WITH_SHAP_PATH.exists(), reason="Phase 6 alerts not generated yet")
def test_saved_alerts_and_shap_additivity() -> None:
    alerts = pd.read_parquet(ALERTS_WITH_SHAP_PATH)
    assert len(alerts) == 4_800  # 100 alerts/day x 48 test days
    assert (alerts["risk_score"] >= 0.0).all() and (alerts["risk_score"] <= 100.0).all()
    assert alerts["summary_reason"].notna().all()
    assert ALERT_EDGES_PATH.exists()
    edges = pd.read_parquet(ALERT_EDGES_PATH)
    assert len(edges) > 0

    summary = json.loads((PHASE6_REPORT_DIR / "phase6_shap_summary.json").read_text(encoding="utf-8"))
    assert summary["shap_max_additivity_error"] < 0.01
    assert (PHASE6_REPORT_DIR / "shap_global_importance.png").exists()
