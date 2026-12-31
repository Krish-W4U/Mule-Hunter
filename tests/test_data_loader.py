"""Tests for Phase 1 data loading, schema validation, and Parquet integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.config import (
    CATEGORICAL_COLUMNS,
    FORBIDDEN_MODEL_INPUTS,
    LABEL_COL,
    PHASE1_REPORT_DIR,
    PROCESSED_PARQUET_PATH,
    RAW_COLUMNS,
    RAW_CSV_PATH,
    TYPOLOGY_COL,
)
from src.data_loader import convert_csv_to_parquet, load_transactions, validate_csv_header


def test_clean_roundtrip_on_small_sample(tmp_path: Path) -> None:
    """Verify chunked conversion works accurately on a tiny synthetic test CSV."""
    sample_csv = tmp_path / "sample.csv"
    sample_parquet = tmp_path / "sample.parquet"
    rows = [
        "10:00:00,2022-10-07,1001,2002,150.50,UK pounds,UK pounds,UK,UK,ACH,0,Normal_Fan_In",
        "10:05:00,2022-10-07,2002,3003,149.00,UK pounds,Dirham,UK,UAE,Cross-border,1,Layered_Fan_Out",
        "10:06:00,2022-10-07,3003,3003,20.00,UK pounds,UK pounds,UK,UK,Cash Deposit,0,Normal_Cash_Deposits",
    ]
    sample_csv.write_text(",".join(RAW_COLUMNS) + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    summary = convert_csv_to_parquet(
        csv_path=sample_csv,
        parquet_path=sample_parquet,
        chunk_size=2,
    )
    assert summary["total_rows"] == 3
    assert summary["total_suspicious"] == 1
    assert summary["is_monotonic_time"] is True
    assert summary["data_quality_issues"]["self_transfers"] == 1

    loaded = load_transactions(sample_parquet)
    assert len(loaded) == 3
    assert int(loaded[LABEL_COL].sum()) == 1
    assert str(loaded["timestamp"].iloc[1]) == "2022-10-07 10:05:00"
    assert loaded[LABEL_COL].dtype == "int8"
    for col in CATEGORICAL_COLUMNS:
        assert isinstance(loaded[col].dtype, pd.CategoricalDtype)


def test_bad_header_rejected(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected CSV columns"):
        validate_csv_header(bad_csv)


@pytest.mark.skipif(not PROCESSED_PARQUET_PATH.exists(), reason="Full Parquet not built yet")
def test_full_parquet_matches_conversion_summary() -> None:
    """Confirm the full Parquet file matches the verified CSV conversion stats."""
    meta = pq.read_metadata(PROCESSED_PARQUET_PATH)
    summary_path = PHASE1_REPORT_DIR / "conversion_summary.json"
    assert summary_path.exists(), "conversion_summary.json missing"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert meta.num_rows == summary["total_rows"]
    assert meta.num_rows > 9_000_000

    # Verify required columns exist and forbidden columns are accurately tracked
    names = set(meta.schema.names)
    assert LABEL_COL in names
    assert TYPOLOGY_COL in names
    assert LABEL_COL in FORBIDDEN_MODEL_INPUTS
    assert TYPOLOGY_COL in FORBIDDEN_MODEL_INPUTS
    assert "timestamp" in names
    assert "Sender_account" in names
    assert "Receiver_account" in names


@pytest.mark.skipif(not PROCESSED_PARQUET_PATH.exists(), reason="Full Parquet not built yet")
def test_full_parquet_no_nulls_and_binary_label() -> None:
    df = load_transactions(
        PROCESSED_PARQUET_PATH,
        columns=["timestamp", "Sender_account", "Receiver_account", "Amount", LABEL_COL],
    )
    assert df.isna().sum().sum() == 0
    assert set(df[LABEL_COL].unique()).issubset({0, 1})
    assert (df["Amount"] >= 0).all()
    assert RAW_CSV_PATH.exists()
    # Parquet must be meaningfully smaller than raw CSV
    assert PROCESSED_PARQUET_PATH.stat().st_size < RAW_CSV_PATH.stat().st_size * 0.5
