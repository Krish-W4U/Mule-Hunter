"""Phase 4: Train and tune LightGBM on strictly past-only features.

Strict ML discipline:
- TRAIN split only for fitting & any resampling / class weighting.
- VALIDATION split (unweighted, real 0.21% prevalence) for early stopping
  and choosing the best configuration.
- TEST split is NOT loaded or touched at all in Phase 4 (reserved for Phase 5).
- Forbidden inputs (Is_laundering, Laundering_type, account, day_idx) are
  explicitly blocked before training.
- Risk scores (0-100) are ranking scores, not proven probabilities of crime.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import FORBIDDEN_MODEL_INPUTS, LABEL_COL, MODELS_DIR, REPORTS_DIR
from src.features import FEATURE_COLUMNS, FEATURES_PARQUET_PATH
from src.metrics import evaluate_account_day_ranking
from src.splits import PHASE2_REPORT_DIR, SPLIT_FILE, TimeSplit

PHASE4_REPORT_DIR = REPORTS_DIR / "phase4"
BEST_MODEL_PATH = MODELS_DIR / "lgbm_mule_hunter.txt"
MODEL_METADATA_PATH = MODELS_DIR / "lgbm_metadata.json"
VAL_PREDICTIONS_PATH = FEATURES_PARQUET_PATH.parent / "val_predictions.parquet"

RANDOM_SEED = 42


def assert_safe_features(cols: list[str]) -> None:
    """Block any label, typology, ID, or time-index leakage."""
    blocked = set(FORBIDDEN_MODEL_INPUTS) | {"account", "day_idx", "timestamp"}
    overlap = blocked.intersection(cols)
    if overlap:
        raise ValueError(f"Forbidden columns found in model features: {sorted(overlap)}")


def _downsample_training_negatives(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    neg_keep_frac: float,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Keep ALL positives and randomly sample a fraction of negatives (TRAIN ONLY)."""
    if not (0.0 < neg_keep_frac < 1.0):
        raise ValueError("neg_keep_frac must be strictly between 0 and 1")
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train == 0)
    n_keep_neg = max(1, int(round(len(neg_idx) * neg_keep_frac)))
    keep_neg = rng.choice(neg_idx, size=n_keep_neg, replace=False)
    keep_idx = np.sort(np.concatenate([pos_idx, keep_neg]))
    return X_train.iloc[keep_idx], y_train[keep_idx]


def train_single_experiment(
    name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    day_val: np.ndarray,
    params: dict[str, Any],
    neg_keep_frac: float | None = None,
    num_boost_round: int = 800,
    early_stopping_rounds: int = 50,
) -> tuple[lgb.Booster, np.ndarray, dict[str, Any]]:
    """Fit one LightGBM candidate on train (optionally resampled) and score on full val."""
    t0 = time.perf_counter()

    if neg_keep_frac is not None:
        X_fit, y_fit = _downsample_training_negatives(X_train, y_train, neg_keep_frac)
        sampling_desc = f"train negatives kept: {neg_keep_frac * 100:.1f}% (all positives kept)"
    else:
        X_fit, y_fit = X_train, y_train
        sampling_desc = "full train data (no resampling)"

    n_fit = len(y_fit)
    n_fit_pos = int(y_fit.sum())

    dtrain = lgb.Dataset(X_fit, label=y_fit, feature_name=FEATURE_COLUMNS, free_raw_data=True)
    # Validation is ALWAYS unweighted full real-prevalence data
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=FEATURE_COLUMNS, free_raw_data=True)

    full_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "force_col_wise": True,
        "max_bin": 127,
        "verbosity": -1,
        "seed": RANDOM_SEED,
        "n_jobs": 4,
        **params,
    }

    booster = lgb.train(
        full_params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
        ],
    )

    val_prob = booster.predict(X_val, num_iteration=booster.best_iteration)
    val_metrics = evaluate_account_day_ranking(day_val, y_val, val_prob)

    elapsed = time.perf_counter() - t0
    info = {
        "name": name,
        "sampling": sampling_desc,
        "train_rows_used": int(n_fit),
        "train_positives_used": n_fit_pos,
        "train_positive_rate_pct": round(100.0 * n_fit_pos / n_fit, 4),
        "params": params,
        "best_iteration": int(booster.best_iteration),
        "elapsed_seconds": round(elapsed, 2),
        "val_metrics": val_metrics,
    }
    del dtrain, dval
    gc.collect()
    return booster, val_prob, info


def get_feature_importance_table(booster: lgb.Booster, top_n: int = 20) -> list[dict[str, Any]]:
    """Return top features ranked by split gain share."""
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    total_gain = float(gains.sum()) or 1.0
    rows = [
        {
            "feature": col,
            "gain": round(float(g), 2),
            "gain_share_pct": round(100.0 * float(g) / total_gain, 2),
            "splits": int(s),
        }
        for col, g, s in zip(FEATURE_COLUMNS, gains, splits)
    ]
    rows.sort(key=lambda r: r["gain"], reverse=True)
    return rows[:top_n]


def run_phase4(
    features_path: Path = FEATURES_PARQUET_PATH,
    split_path: Path = SPLIT_FILE,
    report_dir: Path = PHASE4_REPORT_DIR,
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    val_preds_path: Path = VAL_PREDICTIONS_PATH,
) -> dict[str, Any]:
    """Train & compare LightGBM configs on TRAIN, pick winner on VAL, leave TEST locked."""
    t_all = time.perf_counter()
    assert_safe_features(FEATURE_COLUMNS)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    split = TimeSplit.load(split_path)

    # Load ONLY train + val days from Parquet (pyarrow filter keeps TEST completely untouched!)
    val_end_day = split.val_end_day
    read_cols = ["day_idx", "account", LABEL_COL] + FEATURE_COLUMNS
    df = pd.read_parquet(
        features_path,
        columns=read_cols,
        filters=[("day_idx", "<=", val_end_day)],
    )

    day_arr = df["day_idx"].to_numpy()
    train_mask = split.split_day_mask(day_arr, "train")
    val_mask = split.split_day_mask(day_arr, "val")

    X_train = df.loc[train_mask, FEATURE_COLUMNS]
    y_train = df.loc[train_mask, LABEL_COL].to_numpy(dtype=np.int8)

    val_keys = df.loc[val_mask, ["day_idx", "account", LABEL_COL]].reset_index(drop=True)
    X_val = df.loc[val_mask, FEATURE_COLUMNS]
    y_val = val_keys[LABEL_COL].to_numpy(dtype=np.int8)
    day_val = val_keys["day_idx"].to_numpy()

    # Guard: test split must NOT appear anywhere in loaded data
    assert int(day_arr.max()) <= val_end_day, "TEST split leaked into Phase 4!"
    del df
    gc.collect()

    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    sqrt_pos_weight = round(float(np.sqrt(neg_count / max(pos_count, 1))), 2)

    experiments = [
        {
            "name": "lgb_downsampled_10pct",
            "neg_keep_frac": 0.10,
            "num_boost_round": 400,
            "early_stopping_rounds": 30,
            "params": {
                "learning_rate": 0.08,
                "num_leaves": 63,
                "min_child_samples": 100,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "reg_lambda": 5.0,
                "scale_pos_weight": 1.0,
            },
        },
        {
            "name": "lgb_downsampled_20pct_reg",
            "neg_keep_frac": 0.20,
            "num_boost_round": 400,
            "early_stopping_rounds": 30,
            "params": {
                "learning_rate": 0.06,
                "num_leaves": 63,
                "min_child_samples": 150,
                "feature_fraction": 0.75,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "reg_alpha": 1.0,
                "reg_lambda": 10.0,
                "scale_pos_weight": 1.0,
            },
        },
        {
            "name": "lgb_unweighted",
            "neg_keep_frac": None,
            "num_boost_round": 350,
            "early_stopping_rounds": 30,
            "params": {
                "learning_rate": 0.08,
                "num_leaves": 31,
                "min_child_samples": 150,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "reg_lambda": 5.0,
                "scale_pos_weight": 1.0,
            },
        },
        {
            "name": "lgb_weighted_sqrt",
            "neg_keep_frac": None,
            "num_boost_round": 350,
            "early_stopping_rounds": 30,
            "params": {
                "learning_rate": 0.08,
                "num_leaves": 31,
                "min_child_samples": 150,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "reg_lambda": 5.0,
                "scale_pos_weight": sqrt_pos_weight,
            },
        },
    ]

    results: list[dict[str, Any]] = []
    best_name = ""
    best_pr_auc = -1.0
    best_booster: lgb.Booster | None = None
    best_val_prob: np.ndarray | None = None
    best_info: dict[str, Any] | None = None

    for exp in experiments:
        print(f"Training {exp['name']}...", flush=True)
        booster, val_prob, info = train_single_experiment(
            name=exp["name"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            day_val=day_val,
            params=exp["params"],
            neg_keep_frac=exp["neg_keep_frac"],
            num_boost_round=exp["num_boost_round"],
            early_stopping_rounds=exp["early_stopping_rounds"],
        )
        m = info["val_metrics"]
        print(
            f"  -> best_iter={info['best_iteration']:3d} | PR-AUC={m['pr_auc']:.6f} | "
            f"R@50={m['at_k']['top_50']['mean_daily_recall']:.4f} | "
            f"R@100={m['at_k']['top_100']['mean_daily_recall']:.4f} | "
            f"R@500={m['at_k']['top_500']['mean_daily_recall']:.4f} | "
            f"FA/catch@50={m['at_k']['top_50']['false_alarms_per_true_catch']} | "
            f"{info['elapsed_seconds']}s",
            flush=True,
        )
        results.append(info)
        if m["pr_auc"] > best_pr_auc:
            best_pr_auc = m["pr_auc"]
            best_name = exp["name"]
            best_booster = booster
            best_val_prob = val_prob
            best_info = info

    assert best_booster is not None and best_val_prob is not None and best_info is not None

    # Save winning model & metadata
    best_booster.save_model(str(model_path), num_iteration=best_booster.best_iteration)
    top_features = get_feature_importance_table(best_booster, top_n=25)

    # Save validation predictions (scores scaled 0-100 as ranking score)
    val_preds = val_keys.copy()
    val_preds["raw_prob"] = best_val_prob.astype("float32")
    val_preds["risk_score"] = np.clip(best_val_prob * 100.0, 0.0, 100.0).astype("float32")
    val_preds.to_parquet(val_preds_path, index=False, compression="zstd")

    # Load Phase 2 baseline validation metrics for honest side-by-side comparison
    baseline_val_path = PHASE2_REPORT_DIR / "baseline_val_metrics.json"
    baseline_pr_auc = None
    beats_baseline = None
    if baseline_val_path.exists():
        b_data = json.loads(baseline_val_path.read_text(encoding="utf-8"))
        baseline_pr_auc = b_data["combined_rule_score"]["metrics"]["pr_auc"]
        beats_baseline = bool(best_pr_auc > baseline_pr_auc)

    metadata = {
        "model_name": best_name,
        "model_path": str(model_path),
        "feature_columns": FEATURE_COLUMNS,
        "num_features": len(FEATURE_COLUMNS),
        "best_iteration": best_info["best_iteration"],
        "params": best_info["params"],
        "sampling": best_info["sampling"],
        "train_date_range": f"{split.train_start} -> {split.train_end}",
        "val_date_range": f"{split.val_start} -> {split.val_end}",
        "test_set_status": "LOCKED (not loaded or evaluated in Phase 4)",
        "val_pr_auc": best_pr_auc,
        "baseline_val_pr_auc": baseline_pr_auc,
        "beats_baseline_on_val": beats_baseline,
        "risk_score_note": "risk_score = 100 * raw_prob is a ranking score (0-100), not a proven chance of crime.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary = {
        "selected_model": best_name,
        "test_set_status": "LOCKED (untouched until Phase 5)",
        "baseline_combined_val_pr_auc": baseline_pr_auc,
        "beats_baseline_on_val": beats_baseline,
        "experiments": results,
        "top_features_by_gain": top_features,
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    (report_dir / "phase4_val_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    s = run_phase4()
    print("\n=== PHASE 4 SUMMARY (VALIDATION SET ONLY; TEST LOCKED) ===")
    print(f"Selected model: {s['selected_model']}")
    print(f"Baseline (combined rule) Val PR-AUC: {s['baseline_combined_val_pr_auc']}")
    print(f"Beats baseline on Val: {s['beats_baseline_on_val']}")
    print("\nTop 15 Features by Gain Share:")
    for r in s["top_features_by_gain"][:15]:
        print(f"  {r['feature']:32s} {r['gain_share_pct']:6.2f}%  (splits={r['splits']})")
    print(f"\nTotal elapsed: {s['total_elapsed_seconds']}s")


if __name__ == "__main__":
    main()
