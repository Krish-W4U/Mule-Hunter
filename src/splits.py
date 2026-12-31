"""Chronological 70 / 15 / 15 split on whole calendar days.

Why split by whole calendar days?
- An alert is one (account, day) pair.
- Splitting mid-day would put half of a day in train and half in validation,
  breaking daily Recall@K and leaking same-day behavior.
- Splitting by time mimics real banking: train on the past, tune on the recent
  past (validation), and judge once on the future (test).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import LABEL_COL, REPORTS_DIR

PHASE2_REPORT_DIR = REPORTS_DIR / "phase2"
SPLIT_FILE = PHASE2_REPORT_DIR / "split_config.json"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15


@dataclass(frozen=True)
class TimeSplit:
    """Inclusive calendar-date boundaries for train, validation, and test."""

    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    train_days: int
    val_days: int
    test_days: int
    total_days: int
    origin_date: str  # Day index 0

    def date_to_day_idx(self, date_str: str) -> int:
        return int((pd.Timestamp(date_str) - pd.Timestamp(self.origin_date)).days)

    @property
    def train_end_day(self) -> int:
        return self.date_to_day_idx(self.train_end)

    @property
    def val_start_day(self) -> int:
        return self.date_to_day_idx(self.val_start)

    @property
    def val_end_day(self) -> int:
        return self.date_to_day_idx(self.val_end)

    @property
    def test_start_day(self) -> int:
        return self.date_to_day_idx(self.test_start)

    def split_mask(self, dates: pd.Series, split_name: str) -> pd.Series:
        """Boolean mask selecting transactions in 'train', 'val', or 'test'."""
        d = dates.dt.floor("D")
        if split_name == "train":
            return (d >= pd.Timestamp(self.train_start)) & (d <= pd.Timestamp(self.train_end))
        if split_name == "val":
            return (d >= pd.Timestamp(self.val_start)) & (d <= pd.Timestamp(self.val_end))
        if split_name == "test":
            return (d >= pd.Timestamp(self.test_start)) & (d <= pd.Timestamp(self.test_end))
        raise ValueError(f"Unknown split_name: {split_name!r}")

    def split_day_mask(self, day_idx: np.ndarray, split_name: str) -> np.ndarray:
        """Boolean mask selecting integer day indices in 'train', 'val', or 'test'."""
        if split_name == "train":
            return day_idx <= self.train_end_day
        if split_name == "val":
            return (day_idx >= self.val_start_day) & (day_idx <= self.val_end_day)
        if split_name == "test":
            return day_idx >= self.test_start_day
        raise ValueError(f"Unknown split_name: {split_name!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path = SPLIT_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = SPLIT_FILE) -> "TimeSplit":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def compute_time_split(
    timestamps: pd.Series,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> TimeSplit:
    """Compute non-overlapping chronological 70/15/15 split by whole days."""
    unique_days = pd.Series(timestamps.dt.floor("D").unique()).sort_values().reset_index(drop=True)
    n_days = len(unique_days)
    if n_days < 3:
        raise ValueError(f"Need at least 3 distinct days to split; got {n_days}")

    n_train = max(1, int(round(n_days * train_frac)))
    n_val = max(1, int(round(n_days * val_frac)))
    if n_train + n_val >= n_days:
        n_val = max(1, n_days - n_train - 1)
    n_test = n_days - n_train - n_val

    train_start = unique_days.iloc[0]
    train_end = unique_days.iloc[n_train - 1]
    val_start = unique_days.iloc[n_train]
    val_end = unique_days.iloc[n_train + n_val - 1]
    test_start = unique_days.iloc[n_train + n_val]
    test_end = unique_days.iloc[-1]

    return TimeSplit(
        train_start=str(train_start.date()),
        train_end=str(train_end.date()),
        val_start=str(val_start.date()),
        val_end=str(val_end.date()),
        test_start=str(test_start.date()),
        test_end=str(test_end.date()),
        train_days=n_train,
        val_days=n_val,
        test_days=n_test,
        total_days=n_days,
        origin_date=str(train_start.date()),
    )


def summarize_splits(df: pd.DataFrame, split: TimeSplit) -> dict[str, Any]:
    """Compute honest row, day, suspicious, and account-day counts per split."""
    tx_dates = df["timestamp"].dt.floor("D")
    origin = pd.Timestamp(split.origin_date)
    day_idx = (tx_dates - origin).dt.days.astype("int16").to_numpy()
    senders = df["Sender_account"].to_numpy()
    receivers = df["Receiver_account"].to_numpy()
    labels = df[LABEL_COL].to_numpy()

    total_rows = len(df)
    total_pos = int(labels.sum())
    result: dict[str, Any] = {"split_boundaries": split.to_dict(), "splits": {}}

    for name in ("train", "val", "test"):
        m = split.split_day_mask(day_idx, name)
        n_rows = int(m.sum())
        n_pos = int(labels[m].sum())
        n_days = int(len(np.unique(day_idx[m])))

        # Account-day positive counts inside this split
        ad_s = pd.DataFrame({"day": day_idx[m], "account": senders[m], "y": labels[m]})
        ad_r = pd.DataFrame({"day": day_idx[m], "account": receivers[m], "y": labels[m]})
        ad = pd.concat([ad_s, ad_r], ignore_index=True).groupby(["day", "account"], sort=False)["y"].max()
        n_ad = int(len(ad))
        n_ad_pos = int(ad.sum())
        daily_pos = ad.groupby(level=0).sum()

        result["splits"][name] = {
            "rows": n_rows,
            "row_share_pct": round(100.0 * n_rows / total_rows, 2),
            "days": n_days,
            "day_share_pct": round(100.0 * n_days / split.total_days, 2),
            "suspicious_tx": n_pos,
            "suspicious_tx_share_pct": round(100.0 * n_pos / total_pos, 2),
            "tx_suspicious_rate_pct": round(100.0 * n_pos / n_rows, 4),
            "account_days": n_ad,
            "positive_account_days": n_ad_pos,
            "account_day_positive_rate_pct": round(100.0 * n_ad_pos / n_ad, 4),
            "mean_positive_accounts_per_day": round(float(daily_pos.mean()), 2),
            "min_positive_accounts_per_day": int(daily_pos.min()),
            "max_positive_accounts_per_day": int(daily_pos.max()),
        }
    return result
