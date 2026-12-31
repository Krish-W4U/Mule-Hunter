"""Shared AML evaluation metrics for account-day alerts.

We NEVER use accuracy (flagging nothing gets ~99.8% accuracy!).
Instead we measure:
- PR-AUC (Average Precision): overall ranking quality when positives are rare.
- Daily Recall@K (K = 50, 100, 500): if analysts check the top K accounts each
  day, what fraction of true mule account-days do we catch?
- False alarms per true catch (at top K): how many wasted reviews per real catch.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

DEFAULT_K_LIST = (50, 100, 500)


def evaluate_account_day_ranking(
    day_ids: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    k_list: Iterable[int] = DEFAULT_K_LIST,
) -> dict[str, Any]:
    """Evaluate ranking scores across account-day alerts."""
    if not (len(day_ids) == len(y_true) == len(scores)):
        raise ValueError("day_ids, y_true, and scores must have the same length")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty arrays")

    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    day_ids = np.asarray(day_ids)

    n_rows = int(len(y_true))
    n_pos = int(y_true.sum())
    base_rate = n_pos / n_rows

    # PR-AUC (undefined / 0 if no positives exist)
    pr_auc = float(average_precision_score(y_true, scores)) if n_pos > 0 else 0.0

    # Sort once by (day, score descending) using deterministic tie-breaking
    eval_df = pd.DataFrame({"day": day_ids, "y": y_true, "score": scores})
    eval_df = eval_df.sort_values(["day", "score"], ascending=[True, False], kind="mergesort")
    eval_df["rank_in_day"] = eval_df.groupby("day", sort=False).cumcount() + 1

    daily_pos = eval_df.groupby("day", sort=False)["y"].sum()
    n_days = int(len(daily_pos))

    at_k: dict[str, dict[str, Any]] = {}
    for k in k_list:
        top_k = eval_df[eval_df["rank_in_day"] <= k]
        daily_hits = top_k.groupby("day", sort=False)["y"].sum().reindex(daily_pos.index, fill_value=0)
        # Only average daily recall over days that actually have >=1 positive
        pos_days_mask = daily_pos > 0
        mean_daily_recall = (
            float((daily_hits[pos_days_mask] / daily_pos[pos_days_mask]).mean())
            if pos_days_mask.any()
            else 0.0
        )

        total_alerts = int(len(top_k))
        total_hits = int(top_k["y"].sum())
        false_alarms = total_alerts - total_hits
        pooled_recall = float(total_hits / n_pos) if n_pos > 0 else 0.0
        precision = float(total_hits / total_alerts) if total_alerts > 0 else 0.0
        fa_per_catch = (
            round(float(false_alarms / total_hits), 2) if total_hits > 0 else None
        )

        at_k[f"top_{k}"] = {
            "k": int(k),
            "total_alerts": total_alerts,
            "true_catches": total_hits,
            "false_alarms": false_alarms,
            "mean_daily_recall": round(mean_daily_recall, 4),
            "pooled_recall": round(pooled_recall, 4),
            "precision": round(precision, 4),
            "false_alarms_per_true_catch": fa_per_catch,
        }

    return {
        "num_days": n_days,
        "account_days": n_rows,
        "positive_account_days": n_pos,
        "positive_rate_pct": round(100.0 * base_rate, 4),
        "random_baseline_pr_auc": round(float(base_rate), 6),
        "pr_auc": round(pr_auc, 6),
        "pr_auc_lift_vs_random": round(pr_auc / base_rate, 2) if base_rate > 0 else 0.0,
        "at_k": at_k,
    }


def evaluate_binary_rule(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Evaluate a hard yes/no rule flag (without ranking)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    flagged = tp + fp
    total_pos = tp + fn
    return {
        "flagged_account_days": flagged,
        "flag_rate_pct": round(100.0 * flagged / len(y_true), 4) if len(y_true) > 0 else 0.0,
        "true_catches": tp,
        "false_alarms": fp,
        "missed_positives": fn,
        "recall": round(tp / total_pos, 4) if total_pos > 0 else 0.0,
        "precision": round(tp / flagged, 4) if flagged > 0 else 0.0,
        "false_alarms_per_true_catch": round(fp / tp, 2) if tp > 0 else None,
    }
