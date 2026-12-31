"""Chunked, memory-safe loader that converts SAML-D CSV into Parquet.

Why Parquet?
- CSV stores every number as text and must be re-parsed on every run (~951 MB).
- Parquet is columnar, typed, and compressed (~200 MB), so reading is much
  faster and uses far less RAM on a 16 GB laptop.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import (
    ACCOUNT_COLUMNS,
    CATEGORICAL_COLUMNS,
    DEFAULT_CHUNK_SIZE,
    LABEL_COL,
    PHASE1_REPORT_DIR,
    PROCESSED_PARQUET_PATH,
    RAW_COLUMNS,
    RAW_CSV_PATH,
)

# Output Parquet schema (strict types guarantee every chunk matches)
PARQUET_SCHEMA = pa.schema(
    [
        ("timestamp", pa.timestamp("s")),
        ("Sender_account", pa.int64()),
        ("Receiver_account", pa.int64()),
        ("Amount", pa.float64()),
        ("Payment_currency", pa.string()),
        ("Received_currency", pa.string()),
        ("Sender_bank_location", pa.string()),
        ("Receiver_bank_location", pa.string()),
        ("Payment_type", pa.string()),
        (LABEL_COL, pa.int8()),
        ("Laundering_type", pa.string()),
    ]
)

_DIGITS_ONLY = re.compile(r"^\d+$")


def validate_csv_header(csv_path: Path) -> list[str]:
    """Read only the first row to verify real column names match expectations."""
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if header != RAW_COLUMNS:
        raise ValueError(
            f"Unexpected CSV columns.\nExpected: {RAW_COLUMNS}\nFound:    {header}"
        )
    return header


def _clean_chunk(df: pd.DataFrame, chunk_idx: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse timestamps, enforce strict types, and count data-quality issues."""
    issues = {
        "missing_values": int(df.isna().sum().sum()),
        "bad_timestamps": 0,
        "non_digit_accounts": 0,
        "leading_zero_accounts": 0,
        "negative_amounts": 0,
        "invalid_labels": 0,
        "self_transfers": 0,
    }

    # Combine Date + Time into a single chronological timestamp (second precision)
    dt_series = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )
    issues["bad_timestamps"] = int(dt_series.isna().sum())
    if issues["bad_timestamps"] > 0:
        raise ValueError(
            f"Chunk {chunk_idx}: found {issues['bad_timestamps']} unparseable timestamps"
        )

    # Check account IDs as strings first so we never silently corrupt leading zeros
    for col in ACCOUNT_COLUMNS:
        raw_str = df[col].astype(str).str.strip()
        bad_mask = ~raw_str.str.match(_DIGITS_ONLY)
        issues["non_digit_accounts"] += int(bad_mask.sum())
        if issues["non_digit_accounts"] > 0:
            raise ValueError(f"Chunk {chunk_idx}: non-digit values found in {col}")
        leading_zero_mask = (raw_str.str.len() > 1) & raw_str.str.startswith("0")
        issues["leading_zero_accounts"] += int(leading_zero_mask.sum())
        df[col] = raw_str.astype("int64")

    # Validate amounts
    df["Amount"] = pd.to_numeric(df["Amount"], errors="raise").astype("float64")
    issues["negative_amounts"] = int((df["Amount"] < 0).sum())

    # Validate binary label
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="raise").astype("int8")
    issues["invalid_labels"] = int((~df[LABEL_COL].isin([0, 1])).sum())
    if issues["invalid_labels"] > 0:
        raise ValueError(f"Chunk {chunk_idx}: found non-binary values in {LABEL_COL}")

    # Count self-transfers (useful AML sanity check)
    issues["self_transfers"] = int((df["Sender_account"] == df["Receiver_account"]).sum())

    # Strip whitespace from text columns
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()

    cleaned = pd.DataFrame(
        {
            "timestamp": dt_series.astype("datetime64[s]"),
            "Sender_account": df["Sender_account"],
            "Receiver_account": df["Receiver_account"],
            "Amount": df["Amount"],
            "Payment_currency": df["Payment_currency"],
            "Received_currency": df["Received_currency"],
            "Sender_bank_location": df["Sender_bank_location"],
            "Receiver_bank_location": df["Receiver_bank_location"],
            "Payment_type": df["Payment_type"],
            LABEL_COL: df[LABEL_COL],
            "Laundering_type": df["Laundering_type"],
        }
    )
    return cleaned, issues


def convert_csv_to_parquet(
    csv_path: Path = RAW_CSV_PATH,
    parquet_path: Path = PROCESSED_PARQUET_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Convert SAML-D CSV to compressed Parquet in chunks and return a summary."""
    t0 = time.perf_counter()
    validate_csv_header(csv_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = parquet_path.with_suffix(".parquet.tmp")

    total_rows = 0
    total_suspicious = 0
    is_monotonic_time = True
    prev_max_ts = None
    out_of_order_transitions = 0
    min_ts = None
    max_ts = None

    totals = {
        "missing_values": 0,
        "bad_timestamps": 0,
        "non_digit_accounts": 0,
        "leading_zero_accounts": 0,
        "negative_amounts": 0,
        "invalid_labels": 0,
        "self_transfers": 0,
    }

    writer: pq.ParquetWriter | None = None
    try:
        reader = pd.read_csv(
            csv_path,
            chunksize=chunk_size,
            dtype=str,  # read as text first so we validate every column explicitly
            keep_default_na=True,
        )
        for chunk_idx, raw_chunk in enumerate(reader):
            cleaned, issues = _clean_chunk(raw_chunk, chunk_idx)

            for key, val in issues.items():
                totals[key] += val

            # Track exact chronological ordering across chunks
            ts = cleaned["timestamp"]
            if not ts.is_monotonic_increasing:
                is_monotonic_time = False
                out_of_order_transitions += int((ts.diff().dt.total_seconds() < 0).sum())
            chunk_min = ts.iloc[0] if ts.is_monotonic_increasing else ts.min()
            chunk_max = ts.iloc[-1] if ts.is_monotonic_increasing else ts.max()
            if prev_max_ts is not None and chunk_min < prev_max_ts:
                is_monotonic_time = False
                out_of_order_transitions += 1
            prev_max_ts = chunk_max if prev_max_ts is None else max(prev_max_ts, chunk_max)
            min_ts = ts.min() if min_ts is None else min(min_ts, ts.min())
            max_ts = ts.max() if max_ts is None else max(max_ts, ts.max())

            total_rows += len(cleaned)
            total_suspicious += int(cleaned[LABEL_COL].sum())

            table = pa.Table.from_pandas(cleaned, schema=PARQUET_SCHEMA, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(
                    tmp_path,
                    schema=PARQUET_SCHEMA,
                    compression=compression,
                    use_dictionary=True,
                )
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    tmp_path.replace(parquet_path)
    elapsed_s = time.perf_counter() - t0

    csv_mb = csv_path.stat().st_size / (1024**2)
    parquet_mb = parquet_path.stat().st_size / (1024**2)

    summary = {
        "csv_path": str(csv_path),
        "parquet_path": str(parquet_path),
        "compression": compression,
        "chunk_size": chunk_size,
        "total_rows": total_rows,
        "total_suspicious": total_suspicious,
        "suspicious_rate_pct": round(100.0 * total_suspicious / total_rows, 4),
        "min_timestamp": str(min_ts),
        "max_timestamp": str(max_ts),
        "is_monotonic_time": is_monotonic_time,
        "out_of_order_transitions": out_of_order_transitions,
        "csv_size_mb": round(csv_mb, 2),
        "parquet_size_mb": round(parquet_mb, 2),
        "size_reduction_pct": round(100.0 * (1.0 - parquet_mb / csv_mb), 2),
        "elapsed_seconds": round(elapsed_s, 2),
        "data_quality_issues": totals,
    }
    return summary


def load_transactions(
    parquet_path: Path = PROCESSED_PARQUET_PATH,
    columns: list[str] | None = None,
    as_categorical: bool = True,
) -> pd.DataFrame:
    """Load the processed Parquet dataset efficiently into pandas.

    Converting repeated text columns to pandas 'category' cuts RAM sharply
    (1 byte per row instead of Python object pointers).
    """
    df = pd.read_parquet(parquet_path, columns=columns)
    if as_categorical:
        for col in CATEGORICAL_COLUMNS:
            if col in df.columns:
                df[col] = df[col].astype("category")
    return df


def main() -> None:
    PHASE1_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = convert_csv_to_parquet()
    out_file = PHASE1_REPORT_DIR / "conversion_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
