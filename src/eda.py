"""Phase 1 Exploratory Data Analysis (EDA) for SAML-D.

Produces real statistics and charts directly from data/processed/saml_d.parquet:
- Dataset shape, RAM usage, date span, class balance
- Account-level and account-day alert-unit stats (matching Project Rule #6)
- Amount distributions (normal vs suspicious)
- Full breakdown of all laundering / normal typologies
- Payment types, currencies, bank locations, cross-border / FX mismatches
- Saved JSON summary, Markdown tables, and PNG plots under reports/phase1/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import LABEL_COL, PHASE1_REPORT_DIR, PROCESSED_PARQUET_PATH, TYPOLOGY_COL
from src.data_loader import load_transactions


def _quantiles(series: pd.Series) -> dict[str, float]:
    qs = series.quantile([0.0, 0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0])
    return {
        "min": round(float(qs.loc[0.0]), 2),
        "p01": round(float(qs.loc[0.01]), 2),
        "p25": round(float(qs.loc[0.25]), 2),
        "median": round(float(qs.loc[0.5]), 2),
        "p75": round(float(qs.loc[0.75]), 2),
        "p95": round(float(qs.loc[0.95]), 2),
        "p99": round(float(qs.loc[0.99]), 2),
        "p999": round(float(qs.loc[0.999]), 2),
        "max": round(float(qs.loc[1.0]), 2),
        "mean": round(float(series.mean()), 2),
        "std": round(float(series.std()), 2),
    }


def _rate_table(df: pd.DataFrame, col: str, top_n: int = 20) -> list[dict[str, Any]]:
    grouped = (
        df.groupby(col, observed=True)[LABEL_COL]
        .agg(count="count", suspicious="sum")
        .reset_index()
    )
    grouped["suspicious"] = grouped["suspicious"].astype(int)
    grouped["share_pct"] = 100.0 * grouped["count"] / len(df)
    grouped["suspicious_rate_pct"] = 100.0 * grouped["suspicious"] / grouped["count"]
    grouped = grouped.sort_values("count", ascending=False).head(top_n)
    return [
        {
            col: str(row[col]),
            "count": int(row["count"]),
            "share_pct": round(float(row["share_pct"]), 3),
            "suspicious": int(row["suspicious"]),
            "suspicious_rate_pct": round(float(row["suspicious_rate_pct"]), 4),
        }
        for _, row in grouped.iterrows()
    ]


def compute_account_day_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Preview the alert unit: one (account, day) pair.

    An account-day is positive if that account appears as EITHER sender OR
    receiver on a suspicious transaction that calendar day.
    """
    day_int = (
        df["timestamp"].dt.floor("D").dt.as_unit("s").astype("int64") // 86_400
    ).astype("int32")
    # Build (account, day, label) for sender and receiver roles using compact int arrays
    sender_df = pd.DataFrame(
        {
            "account": df["Sender_account"].to_numpy(),
            "day": day_int.to_numpy(),
            "label": df[LABEL_COL].to_numpy(),
        }
    )
    receiver_df = pd.DataFrame(
        {
            "account": df["Receiver_account"].to_numpy(),
            "day": day_int.to_numpy(),
            "label": df[LABEL_COL].to_numpy(),
        }
    )
    both = pd.concat([sender_df, receiver_df], ignore_index=True)
    del sender_df, receiver_df

    acct_day = both.groupby(["account", "day"], sort=False)["label"].max()
    del both

    total_acct_days = int(len(acct_day))
    pos_acct_days = int(acct_day.sum())

    # Daily positive account counts
    daily_pos = acct_day.groupby(level=1).sum()
    daily_total = acct_day.groupby(level=1).count()

    return {
        "total_account_days": total_acct_days,
        "positive_account_days": pos_acct_days,
        "positive_rate_pct": round(100.0 * pos_acct_days / total_acct_days, 4),
        "avg_active_accounts_per_day": round(float(daily_total.mean()), 1),
        "median_positive_accounts_per_day": round(float(daily_pos.median()), 1),
        "mean_positive_accounts_per_day": round(float(daily_pos.mean()), 2),
        "min_positive_accounts_per_day": int(daily_pos.min()),
        "max_positive_accounts_per_day": int(daily_pos.max()),
        "days_with_zero_positives": int((daily_pos == 0).sum()),
    }


def _make_plots(
    df: pd.DataFrame,
    daily_df: pd.DataFrame,
    typology_df: pd.DataFrame,
    out_dir: Path,
) -> list[str]:
    """Generate clean, readable EDA charts."""
    saved: list[str] = []
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Daily transaction volume & suspicious transactions over time
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(daily_df.index, daily_df["tx_count"], color="#1f77b4", linewidth=1.2)
    axes[0].set_title("Daily Total Transactions (SAML-D Synthetic)")
    axes[0].set_ylabel("Transactions / day")

    axes[1].plot(daily_df.index, daily_df["suspicious_count"], color="#d62728", linewidth=1.2)
    axes[1].set_title("Daily Suspicious Transactions (Is_laundering = 1)")
    axes[1].set_ylabel("Suspicious tx / day")
    axes[1].set_xlabel("Date")

    fig.tight_layout()
    p1 = out_dir / "daily_volume_and_suspicious.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Amount distribution (log10 scale): normal vs suspicious
    normal_amt = df.loc[df[LABEL_COL] == 0, "Amount"]
    susp_amt = df.loc[df[LABEL_COL] == 1, "Amount"]
    normal_pos = np.log10(np.clip(normal_amt.to_numpy(), 1e-2, None))
    susp_pos = np.log10(np.clip(susp_amt.to_numpy(), 1e-2, None))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(normal_pos, bins=80, density=True, alpha=0.55, color="#1f77b4", label="Normal (0)")
    ax.hist(susp_pos, bins=80, density=True, alpha=0.55, color="#d62728", label="Suspicious (1)")
    ax.set_title("Transaction Amount Distribution (log10 scale, density-normalized)")
    ax.set_xlabel("log10(Amount)")
    ax.set_ylabel("Density")
    ticks = [0, 1, 2, 3, 4, 5, 6]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{10**t:,}" for t in ticks])
    ax.legend()
    fig.tight_layout()
    p2 = out_dir / "amount_distribution_log10.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2.name)

    # 3. All suspicious typologies (horizontal bar chart)
    susp_types = typology_df[typology_df["suspicious"] > 0].sort_values("count")
    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(susp_types))))
    ax.barh(susp_types["Laundering_type"].astype(str), susp_types["count"], color="#d62728")
    ax.set_title("Suspicious Typology Counts (SAML-D Synthetic)")
    ax.set_xlabel("Number of transactions")
    for idx, (_, row) in enumerate(susp_types.iterrows()):
        ax.text(row["count"] + max(10, susp_types["count"].max() * 0.01), idx, f"{int(row['count']):,}", va="center", fontsize=8)
    ax.set_xlim(0, susp_types["count"].max() * 1.15)
    fig.tight_layout()
    p3 = out_dir / "suspicious_typologies.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Normal typologies (horizontal bar chart)
    norm_types = typology_df[typology_df["suspicious"] == 0].sort_values("count")
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.4 * len(norm_types))))
    ax.barh(norm_types["Laundering_type"].astype(str), norm_types["count"], color="#1f77b4")
    ax.set_title("Normal Typology Counts (SAML-D Synthetic)")
    ax.set_xlabel("Number of transactions")
    for idx, (_, row) in enumerate(norm_types.iterrows()):
        ax.text(row["count"] + norm_types["count"].max() * 0.01, idx, f"{int(row['count']):,}", va="center", fontsize=8)
    ax.set_xlim(0, norm_types["count"].max() * 1.18)
    fig.tight_layout()
    p4 = out_dir / "normal_typologies.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4.name)

    return saved


def run_eda(
    parquet_path: Path = PROCESSED_PARQUET_PATH,
    out_dir: Path = PHASE1_REPORT_DIR,
) -> dict[str, Any]:
    """Run full Phase 1 EDA on the Parquet dataset and persist reports/charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_transactions(parquet_path, as_categorical=True)

    mem_mb = df.memory_usage(deep=True).sum() / (1024**2)
    n_rows = len(df)
    n_susp = int(df[LABEL_COL].sum())
    n_norm = n_rows - n_susp

    # Unique accounts (sender, receiver, union)
    unique_senders = set(df["Sender_account"].unique())
    unique_receivers = set(df["Receiver_account"].unique())
    all_accounts = unique_senders | unique_receivers
    overlap_accounts = unique_senders & unique_receivers

    # Duplicate rows check (exact duplicates across all columns)
    exact_dups = int(df.duplicated().sum())

    # Daily stats
    dates = df["timestamp"].dt.floor("D")
    daily_df = (
        df.groupby(dates)[LABEL_COL]
        .agg(tx_count="count", suspicious_count="sum")
        .sort_index()
    )
    daily_df["suspicious_count"] = daily_df["suspicious_count"].astype(int)
    daily_df["suspicious_rate_pct"] = 100.0 * daily_df["suspicious_count"] / daily_df["tx_count"]

    # Typology breakdown (all typologies, checking whether any typology mixes labels)
    typology_df = (
        df.groupby(TYPOLOGY_COL, observed=True)[LABEL_COL]
        .agg(count="count", suspicious="sum", min_label="min", max_label="max")
        .reset_index()
    )
    typology_df["suspicious"] = typology_df["suspicious"].astype(int)
    typology_df["share_pct"] = 100.0 * typology_df["count"] / n_rows
    typology_df["is_pure"] = typology_df["min_label"] == typology_df["max_label"]
    typology_df = typology_df.sort_values(["max_label", "count"], ascending=[False, False])
    typology_df.to_csv(out_dir / "typologies.csv", index=False)

    # Cross-border & currency mismatch checks
    cross_border = df["Sender_bank_location"].astype(str) != df["Receiver_bank_location"].astype(str)
    fx_mismatch = df["Payment_currency"].astype(str) != df["Received_currency"].astype(str)

    # Account-day preview (alert unit)
    acct_day_stats = compute_account_day_stats(df)

    # Suspicious amount vs normal amount
    normal_amt = df.loc[df[LABEL_COL] == 0, "Amount"]
    susp_amt = df.loc[df[LABEL_COL] == 1, "Amount"]

    # Hour of day check
    hours = df["timestamp"].dt.hour
    hourly = (
        df.groupby(hours)[LABEL_COL]
        .agg(count="count", suspicious="sum")
        .reset_index()
    )
    hourly["suspicious_rate_pct"] = 100.0 * hourly["suspicious"] / hourly["count"]

    # Plots
    plots = _make_plots(df, daily_df, typology_df, out_dir)

    summary = {
        "rows": n_rows,
        "columns": list(df.columns),
        "ram_usage_mb_with_categories": round(float(mem_mb), 2),
        "missing_values_total": int(df.isna().sum().sum()),
        "exact_duplicate_rows": exact_dups,
        "self_transfer_rows": int((df["Sender_account"] == df["Receiver_account"]).sum()),
        "date_min": str(df["timestamp"].min()),
        "date_max": str(df["timestamp"].max()),
        "num_active_days": int(len(daily_df)),
        "daily_tx_min": int(daily_df["tx_count"].min()),
        "daily_tx_median": round(float(daily_df["tx_count"].median()), 1),
        "daily_tx_max": int(daily_df["tx_count"].max()),
        "daily_susp_min": int(daily_df["suspicious_count"].min()),
        "daily_susp_median": round(float(daily_df["suspicious_count"].median()), 1),
        "daily_susp_max": int(daily_df["suspicious_count"].max()),
        "class_balance": {
            "normal_count": n_norm,
            "suspicious_count": n_susp,
            "suspicious_rate_pct": round(100.0 * n_susp / n_rows, 4),
            "imbalance_ratio_normal_per_suspicious": round(n_norm / n_susp, 1),
        },
        "accounts": {
            "unique_senders": len(unique_senders),
            "unique_receivers": len(unique_receivers),
            "unique_total": len(all_accounts),
            "both_sender_and_receiver": len(overlap_accounts),
        },
        "account_day_alert_unit": acct_day_stats,
        "amount_all": _quantiles(df["Amount"]),
        "amount_normal": _quantiles(normal_amt),
        "amount_suspicious": _quantiles(susp_amt),
        "cross_border": {
            "count": int(cross_border.sum()),
            "share_pct": round(100.0 * float(cross_border.mean()), 3),
            "suspicious_rate_pct": round(
                100.0 * float(df.loc[cross_border, LABEL_COL].mean()), 4
            ),
            "domestic_suspicious_rate_pct": round(
                100.0 * float(df.loc[~cross_border, LABEL_COL].mean()), 4
            ),
        },
        "currency_mismatch": {
            "count": int(fx_mismatch.sum()),
            "share_pct": round(100.0 * float(fx_mismatch.mean()), 3),
            "suspicious_rate_pct": round(
                100.0 * float(df.loc[fx_mismatch, LABEL_COL].mean()), 4
            ),
            "same_currency_suspicious_rate_pct": round(
                100.0 * float(df.loc[~fx_mismatch, LABEL_COL].mean()), 4
            ),
        },
        "num_typologies_total": int(len(typology_df)),
        "num_normal_typologies": int((typology_df["suspicious"] == 0).sum()),
        "num_suspicious_typologies": int((typology_df["suspicious"] > 0).sum()),
        "all_typologies_label_pure": bool(typology_df["is_pure"].all()),
        "typologies": [
            {
                "Laundering_type": str(r["Laundering_type"]),
                "count": int(r["count"]),
                "share_pct": round(float(r["share_pct"]), 4),
                "suspicious": int(r["suspicious"]),
                "is_pure": bool(r["is_pure"]),
            }
            for _, r in typology_df.iterrows()
        ],
        "payment_types": _rate_table(df, "Payment_type"),
        "payment_currencies": _rate_table(df, "Payment_currency"),
        "received_currencies": _rate_table(df, "Received_currency"),
        "sender_bank_locations": _rate_table(df, "Sender_bank_location"),
        "receiver_bank_locations": _rate_table(df, "Receiver_bank_location"),
        "hourly_summary": [
            {
                "hour": int(r["timestamp"]),
                "count": int(r["count"]),
                "suspicious": int(r["suspicious"]),
                "suspicious_rate_pct": round(float(r["suspicious_rate_pct"]), 4),
            }
            for _, r in hourly.iterrows()
        ],
        "plots_saved": plots,
    }

    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_eda()
    print("=== PHASE 1 EDA COMPLETE ===")
    print(f"Rows: {summary['rows']:,} | Suspicious: {summary['class_balance']['suspicious_count']:,} ({summary['class_balance']['suspicious_rate_pct']}%)")
    print(f"Date range: {summary['date_min']} -> {summary['date_max']} ({summary['num_active_days']} active days)")
    print(f"RAM usage (with category dtypes): {summary['ram_usage_mb_with_categories']:.1f} MB")
    print(f"Missing values: {summary['missing_values_total']} | Exact duplicates: {summary['exact_duplicate_rows']:,} | Self-transfers: {summary['self_transfer_rows']:,}")
    print(f"Unique accounts: {summary['accounts']['unique_total']:,} (senders: {summary['accounts']['unique_senders']:,}, receivers: {summary['accounts']['unique_receivers']:,}, both: {summary['accounts']['both_sender_and_receiver']:,})")
    ad = summary["account_day_alert_unit"]
    print(f"Account-days: {ad['total_account_days']:,} | Positive account-days: {ad['positive_account_days']:,} ({ad['positive_rate_pct']}%) | Mean positive/day: {ad['mean_positive_accounts_per_day']}")
    print(f"Typologies: {summary['num_typologies_total']} ({summary['num_normal_typologies']} normal, {summary['num_suspicious_typologies']} suspicious) | All label-pure: {summary['all_typologies_label_pure']}")
    print(f"Plots saved: {summary['plots_saved']}")


if __name__ == "__main__":
    main()
