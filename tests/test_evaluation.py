"""Tests for Phase 5 test evaluation, typology recall math, and held-out typology checks."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.config import LABEL_COL, TYPOLOGY_COL
from src.evaluate import (
    HELDOUT_TYPOLOGY,
    PHASE5_REPORT_DIR,
    TEST_PREDICTIONS_PATH,
    compute_recall_by_typology,
)


def test_compute_recall_by_typology_hand_checked() -> None:
    eval_df = pd.DataFrame(
        {
            "day_idx": [0, 0, 0, 0],
            "account": [10, 20, 30, 40],
            LABEL_COL: [1, 0, 1, 0],
            "score": [90.0, 70.0, 40.0, 10.0],
        }
    )
    typo_map = pd.DataFrame(
        {
            "day_idx": [0, 0],
            "account": [10, 30],
            TYPOLOGY_COL: ["TypeA", "TypeB"],
        }
    )
    res = compute_recall_by_typology(eval_df, typo_map, "score", k_list=(1, 2, 3))
    r_a = res.loc[res[TYPOLOGY_COL] == "TypeA"].iloc[0]
    r_b = res.loc[res[TYPOLOGY_COL] == "TypeB"].iloc[0]
    assert r_a["recall_at_1"] == 1.0
    assert r_b["recall_at_2"] == 0.0
    assert r_b["recall_at_3"] == 1.0


@pytest.mark.skipif(not TEST_PREDICTIONS_PATH.exists(), reason="Phase 5 test report not generated yet")
def test_phase5_outputs_and_holdout_integrity() -> None:
    tp = pd.read_parquet(TEST_PREDICTIONS_PATH)
    assert len(tp) == 1_208_323
    assert int(tp[LABEL_COL].sum()) == 2_992
    assert (tp["risk_score"] >= 0.0).all() and (tp["risk_score"] <= 100.0).all()

    report = json.loads((PHASE5_REPORT_DIR / "phase5_test_report.json").read_text(encoding="utf-8"))
    assert len(report["typology_breakdown_lgbm"]) == 17
    ho = report["holdout_experiment"]
    assert ho["heldout_typology"] == HELDOUT_TYPOLOGY
    assert ho["removed_from_train_pos_account_days"] > 0
    assert ho["removed_from_val_pos_account_days"] > 0
    assert ho["heldout_typology_test_result"]["test_pos_account_days"] > 0
    for plot_name in report["plots_saved"]:
        assert (PHASE5_REPORT_DIR / plot_name).exists()
