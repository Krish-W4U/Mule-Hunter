"""Tests for Phase 4 LightGBM training safety, reproducibility, and saved model contract."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.config import FORBIDDEN_MODEL_INPUTS, LABEL_COL
from src.features import FEATURE_COLUMNS
from src.train import (
    BEST_MODEL_PATH,
    MODEL_METADATA_PATH,
    PHASE4_REPORT_DIR,
    VAL_PREDICTIONS_PATH,
    _downsample_training_negatives,
    assert_safe_features,
)


def test_assert_safe_features_blocks_leakage_columns() -> None:
    assert_safe_features(FEATURE_COLUMNS)
    for bad in (*FORBIDDEN_MODEL_INPUTS, "account", "day_idx", "timestamp"):
        with pytest.raises(ValueError, match="Forbidden columns"):
            assert_safe_features(FEATURE_COLUMNS + [bad])


def test_downsample_keeps_all_positives() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"f1": rng.normal(size=1000)})
    y = np.zeros(1000, dtype=np.int8)
    y[[5, 50, 500, 999]] = 1

    X_sub, y_sub = _downsample_training_negatives(X, y, neg_keep_frac=0.10, seed=42)
    assert int(y_sub.sum()) == 4  # ALL positives preserved
    assert len(y_sub) == 4 + int(round(996 * 0.10))
    assert len(X_sub) == len(y_sub)


@pytest.mark.skipif(not BEST_MODEL_PATH.exists(), reason="Phase 4 model not trained yet")
def test_saved_model_contract_and_predictions() -> None:
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert_safe_features(meta["feature_columns"])
    assert meta["feature_columns"] == FEATURE_COLUMNS

    booster = lgb.Booster(model_file=str(BEST_MODEL_PATH))
    assert booster.feature_name() == FEATURE_COLUMNS

    # Verify NaN handling on gap features produces finite score in [0, 1]
    dummy = pd.DataFrame([{col: 0.0 for col in FEATURE_COLUMNS}])
    dummy["min_in_to_out_sec_1d"] = np.nan
    dummy["days_since_prev_active"] = np.nan
    pred = booster.predict(dummy)
    assert pred.shape == (1,)
    assert np.isfinite(pred[0])
    assert 0.0 <= pred[0] <= 1.0

    # Verify validation predictions table kept full unweighted val set
    vp = pd.read_parquet(VAL_PREDICTIONS_PATH)
    assert len(vp) == 1_240_419
    assert int(vp[LABEL_COL].sum()) == 2_604
    assert (vp["risk_score"] >= 0.0).all() and (vp["risk_score"] <= 100.0).all()

    summary = json.loads((PHASE4_REPORT_DIR / "phase4_val_summary.json").read_text(encoding="utf-8"))
    assert "LOCKED" in summary["test_set_status"]
