"""Phase 5: Final TEST evaluation, per-typology breakdown, and held-out typology test.

Strict rules enforced:
- TEST split (2023-07-07 -> 2023-08-23) is evaluated ONCE with frozen models
  and the frozen Phase 2 rule baseline — zero hyperparameter tuning on test.
- Laundering_type is loaded from the separate lookup table strictly AFTER
  predictions are produced, solely for evaluation reporting.
- Held-out suspicious typology experiment removes `Scatter-Gather` positive
  account-days from BOTH train and val, trains an identical LightGBM model,
  and measures whether it still catches unseen `Scatter-Gather` on TEST.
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
from sklearn.metrics import precision_recall_curve

from src.config import LABEL_COL, MODELS_DIR, PROCESSED_PARQUET_PATH, REPORTS_DIR, TYPOLOGY_COL
from src.data_loader import load_transactions
from src.features import FEATURE_COLUMNS, FEATURES_PARQUET_PATH, POSITIVE_TYPOLOGY_MAP_PATH
from src.metrics import evaluate_account_day_ranking, evaluate_binary_rule
from src.rule_baseline import RULE_FEATURE_COLUMNS, build_daily_account_stats, score_rule_baseline
from src.splits import SPLIT_FILE, TimeSplit
from src.train import BEST_MODEL_PATH, MODEL_METADATA_PATH, RANDOM_SEED, assert_safe_features

PHASE5_REPORT_DIR = REPORTS_DIR / "phase5"
TEST_PREDICTIONS_PATH = FEATURES_PARQUET_PATH.parent / "test_predictions.parquet"
HOLDOUT_MODEL_PATH = MODELS_DIR / "lgbm_holdout_scatter_gather.txt"
HELDOUT_TYPOLOGY = "Scatter-Gather"


def compute_recall_by_typology(
    eval_df: pd.DataFrame,
    typo_map: pd.DataFrame,
    score_col: str,
    k_list: tuple[int, ...] = (50, 100, 500),
) -> pd.DataFrame:
    """Compute Recall@K and median risk score for every suspicious typology.

    `eval_df` must contain columns: ['day_idx', 'account', LABEL_COL, score_col].
    Ranking is computed across ALL account-days inside each calendar day.
    """
    ranked = eval_df[["day_idx", "account", score_col]].sort_values(
        ["day_idx", score_col], ascending=[True, False], kind="mergesort"
    )
    ranked["rank_in_day"] = ranked.groupby("day_idx", sort=False).cumcount() + 1

    # Merge strictly on positive account-days in the evaluated period
    pos_keys = eval_df.loc[eval_df[LABEL_COL] == 1, ["day_idx", "account"]].drop_duplicates()
    joined = (
        pos_keys.merge(typo_map, on=["day_idx", "account"], how="inner")
        .merge(ranked[["day_idx", "account", score_col, "rank_in_day"]], on=["day_idx", "account"], how="left")
    )

    rows: list[dict[str, Any]] = []
    for typo, grp in joined.groupby(TYPOLOGY_COL, observed=True):
        n = int(len(grp))
        rec: dict[str, Any] = {
            TYPOLOGY_COL: str(typo),
            "test_pos_account_days": n,
            "median_score": round(float(grp[score_col].median()), 2),
            "median_rank_in_day": round(float(grp["rank_in_day"].median()), 1),
        }
        for k in k_list:
            hits = int((grp["rank_in_day"] <= k).sum())
            rec[f"hits_at_{k}"] = hits
            rec[f"recall_at_{k}"] = round(hits / n, 4) if n > 0 else 0.0
        rows.append(rec)

    sort_k = 100 if 100 in k_list else k_list[0]
    out = pd.DataFrame(rows).sort_values(f"recall_at_{sort_k}", ascending=True).reset_index(drop=True)
    return out


def _save_pr_curve_plot(
    y_true: np.ndarray,
    lgb_scores: np.ndarray,
    rule_scores: np.ndarray,
    lgb_ap: float,
    rule_ap: float,
    out_path: Path,
) -> None:
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(9, 6))

    p_lgb, r_lgb, _ = precision_recall_curve(y_true, lgb_scores)
    p_rule, r_rule, _ = precision_recall_curve(y_true, rule_scores)

    # Downsample curve points purely for fast plotting
    step_l = max(1, len(r_lgb) // 2000)
    step_r = max(1, len(r_rule) // 2000)

    ax.plot(r_lgb[::step_l], p_lgb[::step_l], color="#0d9488", linewidth=2.0, label=f"LightGBM (PR-AUC = {lgb_ap:.4f})")
    ax.plot(r_rule[::step_r], p_rule[::step_r], color="#e11d48", linewidth=1.8, linestyle="--", label=f"Combined Rule (PR-AUC = {rule_ap:.4f})")
    base_rate = float(y_true.mean())
    ax.axhline(base_rate, color="#64748b", linestyle=":", linewidth=1.2, label=f"Random baseline ({base_rate:.4f})")

    ax.set_title("Precision-Recall Curve on Untouched TEST Set (SAML-D Synthetic)")
    ax.set_xlabel("Recall (fraction of true mule account-days caught)")
    ax.set_ylabel("Precision (fraction of alerts that are true positives)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_daily_recall_plot(
    test_df: pd.DataFrame,
    origin_date: str,
    out_path: Path,
) -> None:
    ranked = test_df[["day_idx", LABEL_COL, "risk_score"]].sort_values(
        ["day_idx", "risk_score"], ascending=[True, False], kind="mergesort"
    )
    ranked["rank_in_day"] = ranked.groupby("day_idx", sort=False).cumcount() + 1
    daily_pos = ranked.groupby("day_idx")[LABEL_COL].sum()

    origin = pd.Timestamp(origin_date)
    dates = [origin + pd.Timedelta(days=int(d)) for d in daily_pos.index]

    fig, ax = plt.subplots(figsize=(12, 5))
    for k, color in ((50, "#0284c7"), (100, "#0d9488"), (500, "#7c3aed")):
        hits = ranked[ranked["rank_in_day"] <= k].groupby("day_idx")[LABEL_COL].sum().reindex(daily_pos.index, fill_value=0)
        rec = (hits / daily_pos.clip(lower=1)).to_numpy()
        ax.plot(dates, rec, linewidth=1.4, label=f"Top {k}/day (mean={rec.mean():.3f})", color=color)

    ax.set_title("LightGBM Daily Recall@K Across Untouched TEST Period")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Recall")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_typology_plot(lgb_typo: pd.DataFrame, rule_typo: pd.DataFrame, out_path: Path) -> None:
    merged = lgb_typo[[TYPOLOGY_COL, "test_pos_account_days", "recall_at_100"]].rename(
        columns={"recall_at_100": "lgb_r100"}
    ).merge(
        rule_typo[[TYPOLOGY_COL, "recall_at_100"]].rename(columns={"recall_at_100": "rule_r100"}),
        on=TYPOLOGY_COL,
        how="left",
    ).sort_values("lgb_r100", ascending=True)

    y = np.arange(len(merged))
    h = 0.38
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.barh(y + h / 2, merged["lgb_r100"], height=h, color="#0d9488", label="LightGBM Recall@100/day")
    ax.barh(y - h / 2, merged["rule_r100"], height=h, color="#e11d48", label="Combined Rule Recall@100/day")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t} (n={n})" for t, n in zip(merged[TYPOLOGY_COL], merged["test_pos_account_days"])], fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Recall at Top 100 alerts/day (TEST set)")
    ax.set_title("Test Recall@100 by Suspicious Typology: LightGBM vs Rule Baseline")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_holdout_plot(full_typo: pd.DataFrame, holdout_typo: pd.DataFrame, heldout_name: str, out_path: Path) -> None:
    comp = full_typo[[TYPOLOGY_COL, "test_pos_account_days", "recall_at_100"]].rename(
        columns={"recall_at_100": "seen_r100"}
    ).merge(
        holdout_typo[[TYPOLOGY_COL, "recall_at_100"]].rename(columns={"recall_at_100": "holdout_r100"}),
        on=TYPOLOGY_COL,
        how="left",
    ).sort_values("holdout_r100", ascending=True)

    y = np.arange(len(comp))
    h = 0.38
    fig, ax = plt.subplots(figsize=(11, 7.5))
    colors = ["#f59e0b" if t == heldout_name else "#2563eb" for t in comp[TYPOLOGY_COL]]
    ax.barh(y + h / 2, comp["seen_r100"], height=h, color="#0d9488", alpha=0.85, label="Full Model (all 17 seen)")
    ax.barh(y - h / 2, comp["holdout_r100"], height=h, color=colors, label=f"Holdout Model ({heldout_name} HELD OUT)")
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{'★ ' if t == heldout_name else ''}{t} (n={n})" for t, n in zip(comp[TYPOLOGY_COL], comp["test_pos_account_days"])],
        fontsize=9,
    )
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Recall at Top 100 alerts/day (TEST set)")
    ax.set_title(f"Held-Out Typology Generalization Test: {heldout_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_holdout_experiment(
    split: TimeSplit,
    typo_map: pd.DataFrame,
    meta: dict[str, Any],
    test_X: pd.DataFrame,
    test_keys: pd.DataFrame,
    heldout_typology: str = HELDOUT_TYPOLOGY,
    holdout_model_path: Path = HOLDOUT_MODEL_PATH,
) -> dict[str, Any]:
    """Train identical LightGBM with one suspicious typology completely removed from train+val."""
    t0 = time.perf_counter()
    assert_safe_features(FEATURE_COLUMNS)

    heldout_pairs = typo_map.loc[typo_map[TYPOLOGY_COL] == heldout_typology, ["day_idx", "account"]].drop_duplicates()

    read_cols = ["day_idx", "account", LABEL_COL] + FEATURE_COLUMNS
    tv_df = pd.read_parquet(
        FEATURES_PARQUET_PATH,
        columns=read_cols,
        filters=[("day_idx", "<=", split.val_end_day)],
    )

    # Mark held-out typology positive account-days and drop them from TRAIN and VAL
    flag_df = heldout_pairs.assign(_is_heldout=np.int8(1))
    tv_df = tv_df.merge(flag_df, on=["day_idx", "account"], how="left")
    is_heldout = tv_df["_is_heldout"].fillna(0).to_numpy(dtype=np.int8) == 1
    tv_df = tv_df.drop(columns=["_is_heldout"])

    removed_train = int((is_heldout & split.split_day_mask(tv_df["day_idx"].to_numpy(), "train")).sum())
    removed_val = int((is_heldout & split.split_day_mask(tv_df["day_idx"].to_numpy(), "val")).sum())
    tv_df = tv_df.loc[~is_heldout].reset_index(drop=True)

    day_arr = tv_df["day_idx"].to_numpy()
    tr_mask = split.split_day_mask(day_arr, "train")
    va_mask = split.split_day_mask(day_arr, "val")

    X_tr = tv_df.loc[tr_mask, FEATURE_COLUMNS]
    y_tr = tv_df.loc[tr_mask, LABEL_COL].to_numpy(dtype=np.int8)
    X_va = tv_df.loc[va_mask, FEATURE_COLUMNS]
    y_va = tv_df.loc[va_mask, LABEL_COL].to_numpy(dtype=np.int8)
    del tv_df
    gc.collect()

    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_COLUMNS, free_raw_data=True)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtrain, feature_name=FEATURE_COLUMNS, free_raw_data=True)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "force_col_wise": True,
        "max_bin": 127,
        "verbosity": -1,
        "seed": RANDOM_SEED,
        "n_jobs": 4,
        **meta["params"],
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=meta["best_iteration"],
        valid_sets=[dval],
        valid_names=["val"],
    )
    booster.save_model(str(holdout_model_path), num_iteration=booster.current_iteration())
    del dtrain, dval, X_tr, X_va
    gc.collect()

    test_prob = booster.predict(test_X)
    test_eval = test_keys.copy()
    test_eval["holdout_risk_score"] = np.clip(test_prob * 100.0, 0.0, 100.0).astype("float32")

    overall_metrics = evaluate_account_day_ranking(
        test_eval["day_idx"].to_numpy(),
        test_eval[LABEL_COL].to_numpy(),
        test_prob,
    )
    typo_df = compute_recall_by_typology(test_eval, typo_map, "holdout_risk_score")
    held_row = typo_df.loc[typo_df[TYPOLOGY_COL] == heldout_typology].iloc[0].to_dict()

    return {
        "heldout_typology": heldout_typology,
        "strategy": "Dropped positive account-days of held-out typology from TRAIN and VAL; kept TEST 100% intact.",
        "removed_from_train_pos_account_days": removed_train,
        "removed_from_val_pos_account_days": removed_val,
        "model_path": str(holdout_model_path),
        "iterations": int(booster.current_iteration()),
        "overall_test_metrics": overall_metrics,
        "heldout_typology_test_result": held_row,
        "typology_table": typo_df,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def run_phase5(
    features_path: Path = FEATURES_PARQUET_PATH,
    raw_parquet_path: Path = PROCESSED_PARQUET_PATH,
    typo_map_path: Path = POSITIVE_TYPOLOGY_MAP_PATH,
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    split_path: Path = SPLIT_FILE,
    report_dir: Path = PHASE5_REPORT_DIR,
    test_preds_path: Path = TEST_PREDICTIONS_PATH,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    report_dir.mkdir(parents=True, exist_ok=True)

    split = TimeSplit.load(split_path)
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert_safe_features(meta["feature_columns"])
    typo_map = pd.read_parquet(typo_map_path)

    # 1. Load TEST split ONLY for frozen evaluation
    print("Loading untouched TEST split...", flush=True)
    test_df = pd.read_parquet(
        features_path,
        columns=["day_idx", "account", LABEL_COL] + FEATURE_COLUMNS,
        filters=[("day_idx", ">=", split.test_start_day)],
    ).reset_index(drop=True)

    test_keys = test_df[["day_idx", "account", LABEL_COL]].copy()
    test_X = test_df[FEATURE_COLUMNS]
    y_test = test_keys[LABEL_COL].to_numpy(dtype=np.int8)
    day_test = test_keys["day_idx"].to_numpy()
    del test_df
    gc.collect()

    # 2. Score frozen LightGBM model on TEST
    print("Scoring frozen LightGBM model on TEST...", flush=True)
    booster = lgb.Booster(model_file=str(model_path))
    lgb_prob = booster.predict(test_X)
    lgb_risk = np.clip(lgb_prob * 100.0, 0.0, 100.0).astype("float32")
    lgb_metrics = evaluate_account_day_ranking(day_test, y_test, lgb_prob)

    # 3. Score frozen Phase 2 rule baseline on TEST
    print("Scoring frozen Phase 2 rule baseline on TEST...", flush=True)
    raw_tx = load_transactions(raw_parquet_path, as_categorical=True)
    test_tx = raw_tx.loc[split.split_mask(raw_tx["timestamp"], "test")].copy()
    del raw_tx
    rule_daily = build_daily_account_stats(test_tx, origin_date=split.origin_date, include_label=False)
    del test_tx
    rule_daily = test_keys.merge(rule_daily, on=["day_idx", "account"], how="left")
    rule_out = score_rule_baseline(rule_daily[RULE_FEATURE_COLUMNS])
    del rule_daily
    gc.collect()

    rule_bin_metrics = evaluate_binary_rule(y_test, rule_out["binary_flag"])
    rule_flow_metrics = evaluate_account_day_ranking(day_test, y_test, rule_out["flow_score"])
    rule_comb_metrics = evaluate_account_day_ranking(day_test, y_test, rule_out["combined_score"])

    # Save test predictions for Phases 6, 7, 8, 9
    preds_df = test_keys.copy()
    preds_df["raw_prob"] = lgb_prob.astype("float32")
    preds_df["risk_score"] = lgb_risk
    preds_df["rule_flow_score"] = rule_out["flow_score"]
    preds_df["rule_combined_score"] = rule_out["combined_score"]
    preds_df["rule_binary_flag"] = rule_out["binary_flag"]
    preds_df.to_parquet(test_preds_path, index=False, compression="zstd")

    # 4. Breakdown by all 17 suspicious typologies (TEST only!)
    lgb_typo_df = compute_recall_by_typology(preds_df, typo_map, "risk_score")
    rule_typo_df = compute_recall_by_typology(preds_df, typo_map, "rule_combined_score")
    lgb_typo_df.to_csv(report_dir / "recall_by_typology_lgbm_test.csv", index=False)
    rule_typo_df.to_csv(report_dir / "recall_by_typology_rule_test.csv", index=False)

    # 5. Charts for full TEST evaluation
    _save_pr_curve_plot(
        y_test,
        lgb_prob,
        rule_out["combined_score"],
        lgb_metrics["pr_auc"],
        rule_comb_metrics["pr_auc"],
        report_dir / "pr_curve_test.png",
    )
    _save_daily_recall_plot(preds_df, split.origin_date, report_dir / "daily_recall_test.png")
    _save_typology_plot(lgb_typo_df, rule_typo_df, report_dir / "recall_by_typology_test.png")

    # 6. Held-out suspicious typology test (Scatter-Gather)
    print(f"Running held-out typology experiment ({HELDOUT_TYPOLOGY})...", flush=True)
    holdout_res = run_holdout_experiment(
        split=split,
        typo_map=typo_map,
        meta=meta,
        test_X=test_X,
        test_keys=test_keys,
        heldout_typology=HELDOUT_TYPOLOGY,
    )
    holdout_typo_df = holdout_res.pop("typology_table")
    holdout_typo_df.to_csv(report_dir / "holdout_recall_by_typology_test.csv", index=False)
    _save_holdout_plot(lgb_typo_df, holdout_typo_df, HELDOUT_TYPOLOGY, report_dir / "holdout_scatter_gather.png")

    seen_held_row = lgb_typo_df.loc[lgb_typo_df[TYPOLOGY_COL] == HELDOUT_TYPOLOGY].iloc[0].to_dict()
    holdout_res["seen_typology_test_result"] = seen_held_row

    # Check partial final day sensitivity (2023-08-23 ended at 10:57 AM)
    full_days_mask = day_test < int(day_test.max())
    lgb_metrics_excl_partial = evaluate_account_day_ranking(
        day_test[full_days_mask], y_test[full_days_mask], lgb_prob[full_days_mask]
    )

    summary = {
        "test_date_range": f"{split.test_start} -> {split.test_end}",
        "test_note": "Final day 2023-08-23 ends at 10:57:12 (partial day). Both all-day and full-days-only metrics reported.",
        "model_selected": meta["model_name"],
        "test_results": {
            "rule_binary": rule_bin_metrics,
            "rule_flow_only": rule_flow_metrics,
            "rule_combined": rule_comb_metrics,
            "lgbm_final": lgb_metrics,
            "lgbm_final_excluding_partial_last_day": lgb_metrics_excl_partial,
        },
        "beats_combined_rule_on_test": bool(lgb_metrics["pr_auc"] > rule_comb_metrics["pr_auc"]),
        "typology_breakdown_lgbm": lgb_typo_df.to_dict(orient="records"),
        "typology_breakdown_rule_combined": rule_typo_df.to_dict(orient="records"),
        "holdout_experiment": holdout_res,
        "plots_saved": [
            "pr_curve_test.png",
            "daily_recall_test.png",
            "recall_by_typology_test.png",
            "holdout_scatter_gather.png",
        ],
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    (report_dir / "phase5_test_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    s = run_phase5()
    tr = s["test_results"]
    print("\n=== PHASE 5 FINAL TEST REPORT (2023-07-07 -> 2023-08-23) ===")
    rb = tr["rule_binary"]
    print(
        f"Binary rule   -> flagged={rb['flagged_account_days']:,} | caught={rb['true_catches']:,} | "
        f"FA={rb['false_alarms']:,} | recall={rb['recall']:.4f} | FA/catch={rb['false_alarms_per_true_catch']}"
    )
    for key, label in (
        ("rule_flow_only", "Flow rule    "),
        ("rule_combined", "Combined rule"),
        ("lgbm_final", "LightGBM     "),
        ("lgbm_final_excluding_partial_last_day", "LightGBM (47d)"),
    ):
        m = tr[key]
        print(
            f"{label} -> PR-AUC={m['pr_auc']:.6f} (rand={m['random_baseline_pr_auc']:.6f}, lift={m['pr_auc_lift_vs_random']}x) | "
            f"R@50={m['at_k']['top_50']['mean_daily_recall']:.4f} (FA/c={m['at_k']['top_50']['false_alarms_per_true_catch']}) | "
            f"R@100={m['at_k']['top_100']['mean_daily_recall']:.4f} (FA/c={m['at_k']['top_100']['false_alarms_per_true_catch']}) | "
            f"R@500={m['at_k']['top_500']['mean_daily_recall']:.4f} (FA/c={m['at_k']['top_500']['false_alarms_per_true_catch']})"
        )

    print("\n=== TEST RECALL BY SUSPICIOUS TYPOLOGY (LightGBM, sorted worst -> best @100) ===")
    for r in s["typology_breakdown_lgbm"]:
        print(
            f"  {r[TYPOLOGY_COL]:22s} n={r['test_pos_account_days']:3d} | "
            f"R@50={r['recall_at_50']:.3f} | R@100={r['recall_at_100']:.3f} | R@500={r['recall_at_500']:.3f} | "
            f"med_score={r['median_score']:5.1f}"
        )

    ho = s["holdout_experiment"]
    seen = ho["seen_typology_test_result"]
    held = ho["heldout_typology_test_result"]
    print(f"\n=== HELD-OUT TYPOLOGY TEST: {ho['heldout_typology']} ===")
    print(f"Removed {ho['removed_from_train_pos_account_days']} train + {ho['removed_from_val_pos_account_days']} val positive rows")
    print(f"Holdout overall TEST PR-AUC: {ho['overall_test_metrics']['pr_auc']:.6f}")
    print(
        f"  WHEN SEEN     : R@50={seen['recall_at_50']:.3f} | R@100={seen['recall_at_100']:.3f} | R@500={seen['recall_at_500']:.3f} | med_score={seen['median_score']:.1f}"
    )
    print(
        f"  WHEN HELD OUT : R@50={held['recall_at_50']:.3f} | R@100={held['recall_at_100']:.3f} | R@500={held['recall_at_500']:.3f} | med_score={held['median_score']:.1f}"
    )
    print(f"\nTotal elapsed: {s['total_elapsed_seconds']}s")


if __name__ == "__main__":
    main()
