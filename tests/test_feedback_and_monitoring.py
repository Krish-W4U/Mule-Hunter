"""Tests for Phase 8 SQLite feedback store, PSI drift math, and delayed-label causality."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.feedback_store import (
    get_all_feedback_df,
    get_feedback,
    get_feedback_counts,
    init_db,
    save_feedback,
)
from src.monitoring import (
    LABEL_DELAY_DAYS,
    PHASE8_REPORT_DIR,
    classify_psi,
    compute_psi,
    select_matured_training_days,
)


def test_feedback_sqlite_crud_and_validation(tmp_path: Path) -> None:
    db = tmp_path / "test_feedback.db"
    init_db(db)
    assert get_feedback("2023-08-23", 12345, db_path=db) is None
    assert get_feedback_counts(db)["total"] == 0

    save_feedback("2023-08-23", 12345, "real", note="Rapid cash-out", risk_score=98.5, db_path=db)
    rec = get_feedback("2023-08-23", 12345, db_path=db)
    assert rec is not None
    assert rec["decision"] == "real"
    assert rec["note"] == "Rapid cash-out"

    # Upsert updates the same (date, account) instead of duplicating
    save_feedback("2023-08-23", 12345, "false", note="Verified charity", risk_score=98.5, db_path=db)
    df = get_all_feedback_df(db)
    assert len(df) == 1
    assert df.iloc[0]["decision"] == "false"
    assert get_feedback_counts(db) == {"total": 1, "real": 0, "false": 1, "unsure": 0}

    with pytest.raises(ValueError, match="Invalid decision"):
        save_feedback("2023-08-23", 12345, "maybe", db_path=db)


def test_psi_drift_math() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=10_000)
    same = rng.normal(loc=0.0, scale=1.0, size=10_000)
    shifted = rng.normal(loc=2.0, scale=1.0, size=10_000)

    psi_zero = compute_psi(ref, ref)
    psi_same = compute_psi(ref, same)
    psi_shift = compute_psi(ref, shifted)

    assert psi_zero == pytest.approx(0.0, abs=1e-9)
    assert psi_same < 0.05
    assert classify_psi(psi_same) == "stable"
    assert psi_shift > 0.25
    assert classify_psi(psi_shift) == "major_drift"


def test_delayed_label_mask_strictly_excludes_unmatured_days() -> None:
    days = np.arange(0, 100)
    mask = select_matured_training_days(days, cutoff_day=80, label_delay_days=LABEL_DELAY_DAYS)
    # Only days <= 52 (80 - 28) are allowed!
    assert int(days[mask].max()) == 52
    assert not mask[53:].any()


@pytest.mark.skipif(
    not (PHASE8_REPORT_DIR / "phase8_monitoring_report.json").exists(),
    reason="Phase 8 report not generated yet",
)
def test_phase8_report_integrity() -> None:
    report = json.loads((PHASE8_REPORT_DIR / "phase8_monitoring_report.json").read_text(encoding="utf-8"))
    assert len(report["monthly_retraining"]["rounds"]) == 3
    for r in report["monthly_retraining"]["rounds"]:
        assert r["latest_known_label_date"] < r["eval_start_date"]
    assert len(report["drift_checks"]["feature_drift"]) == 15
    for plot_name in report["plots_saved"]:
        assert (PHASE8_REPORT_DIR / plot_name).exists()
