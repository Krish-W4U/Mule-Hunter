"""Phase 8: Delayed labels, monthly retraining simulation, and PSI drift checks.

Why delayed labels?
- In real banking AML, investigations take weeks to confirm whether an alert
  was genuinely suspicious. On day T, labels from the last ~28 days are NOT
  yet known!
- Retraining with yesterday's labels would cheat. Here we strictly filter
  training data to `day_idx <= cutoff_day - label_delay_days`.

Why PSI (Population Stability Index)?
- Measures how much a feature or risk score distribution has shifted between a
  reference period (TRAIN) and a recent period (TEST):
    * PSI < 0.10         -> Stable
    * 0.10 <= PSI < 0.25 -> Moderate shift (monitor closely)
    * PSI >= 0.25        -> Major drift (investigate / retrain)
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import LABEL_COL, REPORTS_DIR
from src.evaluate import TEST_PREDICTIONS_PATH
from src.features import FEATURE_COLUMNS, FEATURES_PARQUET_PATH
from src.metrics import evaluate_account_day_ranking
from src.splits import SPLIT_FILE, TimeSplit
from src.train import MODEL_METADATA_PATH, RANDOM_SEED, VAL_PREDICTIONS_PATH, assert_safe_features

PHASE8_REPORT_DIR = REPORTS_DIR / "phase8"
LABEL_DELAY_DAYS = 28


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from `reference`."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Quantile edges on reference data (deduplicated for sparse/binary features)
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    # Expand outer edges so extreme values in `current` are counted cleanly
    edges = edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def classify_psi(psi_val: float) -> str:
    if psi_val >= 0.25:
        return "major_drift"
    if psi_val >= 0.10:
        return "moderate_shift"
    return "stable"


def select_matured_training_days(
    day_idx: np.ndarray,
    cutoff_day: int,
    label_delay_days: int = LABEL_DELAY_DAYS,
) -> np.ndarray:
    """Boolean mask of rows whose confirmed labels are known by `cutoff_day`."""
    max_known_day = int(cutoff_day) - int(label_delay_days)
    return day_idx <= max_known_day


def run_drift_checks(
    features_path: Path = FEATURES_PARQUET_PATH,
    split: TimeSplit | None = None,
    val_preds_path: Path = VAL_PREDICTIONS_PATH,
    test_preds_path: Path = TEST_PREDICTIONS_PATH,
    top_features: list[str] | None = None,
) -> dict[str, Any]:
    """Compute PSI drift on top behavioral features (TRAIN vs TEST) and risk scores (VAL vs TEST)."""
    if split is None:
        split = TimeSplit.load(SPLIT_FILE)
    if top_features is None:
        meta_path = REPORTS_DIR / "phase4" / "phase4_val_summary.json"
        if meta_path.exists():
            p4 = json.loads(meta_path.read_text(encoding="utf-8"))
            top_features = [r["feature"] for r in p4["top_features_by_gain"][:15]]
        else:
            top_features = FEATURE_COLUMNS[:15]

    cols = ["day_idx"] + top_features
    tr_df = pd.read_parquet(features_path, columns=cols, filters=[("day_idx", "<=", split.train_end_day)])
    te_df = pd.read_parquet(features_path, columns=cols, filters=[("day_idx", ">=", split.test_start_day)])

    feature_drift: list[dict[str, Any]] = []
    for col in top_features:
        ref_vals = tr_df[col].to_numpy()
        cur_vals = te_df[col].to_numpy()
        psi_val = compute_psi(ref_vals, cur_vals, n_bins=10)
        ref_nan_pct = 100.0 * float(np.isnan(ref_vals.astype(np.float64)).mean())
        cur_nan_pct = 100.0 * float(np.isnan(cur_vals.astype(np.float64)).mean())
        feature_drift.append(
            {
                "feature": col,
                "psi": round(psi_val, 5),
                "status": classify_psi(psi_val),
                "train_nan_pct": round(ref_nan_pct, 2),
                "test_nan_pct": round(cur_nan_pct, 2),
                "train_mean": round(float(np.nanmean(ref_vals)), 3),
                "test_mean": round(float(np.nanmean(cur_vals)), 3),
            }
        )
    del tr_df, te_df
    gc.collect()

    feature_drift.sort(key=lambda r: r["psi"], reverse=True)

    # Risk score drift (VAL vs TEST)
    vp = pd.read_parquet(val_preds_path, columns=["risk_score"])
    tp = pd.read_parquet(test_preds_path, columns=["risk_score"])
    score_psi = compute_psi(vp["risk_score"].to_numpy(), tp["risk_score"].to_numpy(), n_bins=10)

    return {
        "reference_period": f"{split.train_start} -> {split.train_end}",
        "comparison_period": f"{split.test_start} -> {split.test_end}",
        "thresholds": {"stable": "< 0.10", "moderate_shift": "0.10 - 0.25", "major_drift": ">= 0.25"},
        "score_drift_val_vs_test": {
            "psi": round(score_psi, 5),
            "status": classify_psi(score_psi),
            "val_mean_score": round(float(vp["risk_score"].mean()), 4),
            "test_mean_score": round(float(tp["risk_score"].mean()), 4),
            "val_p99_score": round(float(vp["risk_score"].quantile(0.99)), 4),
            "test_p99_score": round(float(tp["risk_score"].quantile(0.99)), 4),
        },
        "feature_drift": feature_drift,
    }


def _train_compact_model(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    params: dict[str, Any],
    num_rounds: int,
) -> lgb.Booster:
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_COLUMNS, free_raw_data=True)
    full_params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "force_col_wise": True,
        "max_bin": 127,
        "verbosity": -1,
        "seed": RANDOM_SEED,
        "n_jobs": 4,
        **params,
    }
    booster = lgb.train(full_params, dtrain, num_boost_round=num_rounds)
    del dtrain
    return booster


def run_monthly_retraining_simulation(
    features_path: Path = FEATURES_PARQUET_PATH,
    split: TimeSplit | None = None,
    meta: dict[str, Any] | None = None,
    label_delay_days: int = LABEL_DELAY_DAYS,
) -> dict[str, Any]:
    """Compare a FROZEN model vs MONTHLY RETRAINED models under a 28-day label delay.

    Three unseen forward evaluation windows (~1 month each):
    - Round 1: score days [val_start, val_start + 30)   (cutoff = val_start - 1)
    - Round 2: score days [val_start + 30, val_start + 60)
    - Round 3: score days [val_start + 60, max_day]
    At every round, training uses ONLY labels from `day_idx <= cutoff - 28`.
    """
    if split is None:
        split = TimeSplit.load(SPLIT_FILE)
    if meta is None:
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert_safe_features(FEATURE_COLUMNS)

    origin = pd.Timestamp(split.origin_date)
    df = pd.read_parquet(features_path, columns=["day_idx", LABEL_COL] + FEATURE_COLUMNS)
    day_arr = df["day_idx"].to_numpy()
    max_day = int(day_arr.max())

    s0 = split.val_start_day
    windows = [
        ("Month 1 (May-Jun)", s0 - 1, s0, s0 + 29),
        ("Month 2 (Jun-Jul)", s0 + 29, s0 + 30, s0 + 59),
        ("Month 3 (Jul-Aug)", s0 + 59, s0 + 60, max_day),
    ]

    # Lighter rounds (200) keeps all 4 fits crisp & fast on a 16 GB laptop
    sim_params = {**meta["params"], "learning_rate": 0.08}
    num_rounds = 200

    # Frozen baseline: trained ONCE at start of Month 1 with strict 28-day label delay
    frozen_cutoff = windows[0][1]
    frozen_mask = select_matured_training_days(day_arr, frozen_cutoff, label_delay_days)
    frozen_max_day = int(day_arr[frozen_mask].max())
    print(f"Training FROZEN delayed-label model (labels <= day {frozen_max_day})...", flush=True)
    frozen_model = _train_compact_model(
        df.loc[frozen_mask, FEATURE_COLUMNS],
        df.loc[frozen_mask, LABEL_COL].to_numpy(dtype=np.int8),
        sim_params,
        num_rounds,
    )

    rounds_out: list[dict[str, Any]] = []
    for label, cutoff_day, eval_start, eval_end in windows:
        eval_mask = (day_arr >= eval_start) & (day_arr <= eval_end)
        X_eval = df.loc[eval_mask, FEATURE_COLUMNS]
        y_eval = df.loc[eval_mask, LABEL_COL].to_numpy(dtype=np.int8)
        d_eval = day_arr[eval_mask]

        # Score frozen model
        p_frozen = frozen_model.predict(X_eval)
        m_frozen = evaluate_account_day_ranking(d_eval, y_eval, p_frozen)

        # Monthly retrain using ONLY labels matured >= 28 days before cutoff_day
        tr_mask = select_matured_training_days(day_arr, cutoff_day, label_delay_days)
        max_tr_day = int(day_arr[tr_mask].max())
        assert max_tr_day <= cutoff_day - label_delay_days, "Delayed-label rule violated!"

        if cutoff_day == frozen_cutoff:
            retrained_model = frozen_model
        else:
            print(f"Retraining {label} model (cutoff day {cutoff_day}, labels <= day {max_tr_day})...", flush=True)
            retrained_model = _train_compact_model(
                df.loc[tr_mask, FEATURE_COLUMNS],
                df.loc[tr_mask, LABEL_COL].to_numpy(dtype=np.int8),
                sim_params,
                num_rounds,
            )

        p_ret = retrained_model.predict(X_eval)
        m_ret = evaluate_account_day_ranking(d_eval, y_eval, p_ret)

        rounds_out.append(
            {
                "window_label": label,
                "cutoff_date": str((origin + pd.Timedelta(days=int(cutoff_day))).date()),
                "latest_known_label_date": str((origin + pd.Timedelta(days=max_tr_day)).date()),
                "eval_start_date": str((origin + pd.Timedelta(days=int(eval_start))).date()),
                "eval_end_date": str((origin + pd.Timedelta(days=int(eval_end))).date()),
                "train_rows_matured": int(tr_mask.sum()),
                "train_positives_matured": int(df.loc[tr_mask, LABEL_COL].sum()),
                "eval_account_days": int(eval_mask.sum()),
                "eval_positives": int(y_eval.sum()),
                "frozen": {
                    "pr_auc": m_frozen["pr_auc"],
                    "recall_at_100": m_frozen["at_k"]["top_100"]["mean_daily_recall"],
                    "fa_per_catch_at_100": m_frozen["at_k"]["top_100"]["false_alarms_per_true_catch"],
                },
                "monthly_retrained": {
                    "pr_auc": m_ret["pr_auc"],
                    "recall_at_100": m_ret["at_k"]["top_100"]["mean_daily_recall"],
                    "fa_per_catch_at_100": m_ret["at_k"]["top_100"]["false_alarms_per_true_catch"],
                },
            }
        )
        if cutoff_day != frozen_cutoff:
            del retrained_model
            gc.collect()

    del df, frozen_model
    gc.collect()
    return {
        "label_delay_days": label_delay_days,
        "rounds": rounds_out,
    }


def _save_drift_plot(feature_drift: list[dict[str, Any]], out_path: Path) -> None:
    items = sorted(feature_drift, key=lambda r: r["psi"])
    feats = [r["feature"] for r in items]
    psis = [r["psi"] for r in items]
    colors = ["#f43f5e" if v >= 0.25 else "#f59e0b" if v >= 0.10 else "#10b981" for v in psis]

    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feats, psis, color=colors)
    ax.axvline(0.10, color="#f59e0b", linestyle="--", linewidth=1.3, label="Moderate shift (0.10)")
    ax.axvline(0.25, color="#f43f5e", linestyle="--", linewidth=1.3, label="Major drift (0.25)")
    ax.set_xlabel("PSI (Population Stability Index) — TRAIN vs TEST")
    ax.set_title("Feature Distribution Drift Check (Top 15 Model Features)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_retraining_plot(rounds: list[dict[str, Any]], out_path: Path) -> None:
    labels = [r["window_label"] for r in rounds]
    frozen_ap = [r["frozen"]["pr_auc"] for r in rounds]
    retrained_ap = [r["monthly_retrained"]["pr_auc"] for r in rounds]

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w / 2, frozen_ap, width=w, color="#64748b", label="Frozen model (28d delay)")
    b2 = ax.bar(x + w / 2, retrained_ap, width=w, color="#0d9488", label="Monthly retrained (28d delay)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, min(1.05, max(max(frozen_ap), max(retrained_ap)) + 0.10))
    ax.set_ylabel("PR-AUC on Next 30 Unseen Days")
    ax.set_title("Monthly Retraining vs Frozen Model (28-Day Label Delay)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_phase8(report_dir: Path = PHASE8_REPORT_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    report_dir.mkdir(parents=True, exist_ok=True)
    split = TimeSplit.load(SPLIT_FILE)

    print("Running PSI drift checks (TRAIN vs TEST features, VAL vs TEST scores)...", flush=True)
    drift = run_drift_checks(split=split)
    _save_drift_plot(drift["feature_drift"], report_dir / "drift_psi_top_features.png")

    print("Running monthly retraining simulation with 28-day label delay...", flush=True)
    retraining = run_monthly_retraining_simulation(split=split)
    _save_retraining_plot(retraining["rounds"], report_dir / "monthly_retraining_comparison.png")

    summary = {
        "drift_checks": drift,
        "monthly_retraining": retraining,
        "plots_saved": [
            "drift_psi_top_features.png",
            "monthly_retraining_comparison.png",
        ],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (report_dir / "phase8_monitoring_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    s = run_phase8()
    sd = s["drift_checks"]["score_drift_val_vs_test"]
    print("\n=== PHASE 8 DRIFT CHECKS ===")
    print(f"Risk score PSI (VAL vs TEST): {sd['psi']:.5f} ({sd['status']}) | mean {sd['val_mean_score']} -> {sd['test_mean_score']}")
    print("Top 8 feature PSI (TRAIN vs TEST):")
    for r in s["drift_checks"]["feature_drift"][:8]:
        print(f"  {r['feature']:30s} PSI={r['psi']:.5f} ({r['status']})")

    print("\n=== PHASE 8 MONTHLY RETRAINING (28-DAY LABEL DELAY) ===")
    for r in s["monthly_retraining"]["rounds"]:
        print(
            f"  {r['window_label']:18s} | labels <= {r['latest_known_label_date']} | "
            f"Frozen PR-AUC={r['frozen']['pr_auc']:.4f} (R@100={r['frozen']['recall_at_100']:.3f}) | "
            f"Retrained PR-AUC={r['monthly_retrained']['pr_auc']:.4f} (R@100={r['monthly_retrained']['recall_at_100']:.3f})"
        )
    print(f"\nElapsed: {s['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
