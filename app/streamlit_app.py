"""Mule-Hunter Streamlit Dashboard (Phase 7).

Four views matching the project plan:
1. Alert List   — daily ranked mule alerts with plain-English top reasons
2. Account Page — risk score, SHAP reasons (up & down), behavioral clues, recent txs
3. Money Map    — compact NetworkX directed flow graph around the selected account
4. Results      — real TEST metrics vs rule baseline, typology recall, holdout test, SHAP

Important notice displayed prominently:
- SAML-D is a synthetic (computer-generated) dataset (CC BY-NC-SA 4.0).
- Risk Score (0-100) is a ranking score, NOT a proven chance of crime.
- Never upload real customer data.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sys

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import LABEL_COL, REPORTS_DIR, TYPOLOGY_COL
from src.explainer import ALERT_EDGES_PATH, ALERTS_WITH_SHAP_PATH, PHASE6_REPORT_DIR
from src.feedback_store import (
    get_all_feedback_df,
    get_feedback,
    get_feedback_counts,
    save_feedback,
)
from src.graph_view import build_ego_graph, render_money_map_figure

PHASE5_REPORT_DIR = REPORTS_DIR / "phase5"
PHASE8_REPORT_DIR = REPORTS_DIR / "phase8"

st.set_page_config(
    page_title="Mule-Hunter | AML Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark cyber-analytical styling matching the project's index.html aesthetic
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #060913 0%, #0b1024 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #070b18;
        border-right: 1px solid rgba(0, 229, 255, 0.18);
    }
    .mh-banner {
        background: linear-gradient(90deg, rgba(6, 182, 212, 0.14), rgba(168, 85, 247, 0.14));
        border: 1px solid rgba(6, 182, 212, 0.35);
        border-radius: 14px;
        padding: 14px 20px;
        margin-bottom: 18px;
    }
    .mh-title {
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .mh-sub {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 4px;
    }
    .mh-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.45);
        margin-left: 10px;
        vertical-align: middle;
    }
    .mh-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .mh-score-big {
        font-size: 2.8rem;
        font-weight: 800;
        line-height: 1;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] label {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _show_figure_inline(fig: plt.Figure, alt: str = "chart", caption: str | None = None) -> None:
    """Render a matplotlib figure as an inline base64 PNG <img> (immune to blocked JS chunks)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cap_html = f"<div style='color:#94a3b8;font-size:0.82rem;margin-top:4px;'>{caption}</div>" if caption else ""
    st.markdown(
        f"<img src='data:image/png;base64,{b64}' alt='{alt}' style='width:100%;border-radius:10px;border:1px solid rgba(56,189,248,0.18);'/>{cap_html}",
        unsafe_allow_html=True,
    )


def _show_png_inline(path: Path, caption: str | None = None) -> None:
    """Render a saved PNG file as an inline base64 <img>."""
    if not path.exists():
        st.warning(f"Chart missing: `{path.name}`")
        return
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    cap_html = f"<div style='color:#94a3b8;font-size:0.82rem;margin-top:4px;'>{caption}</div>" if caption else ""
    st.markdown(
        f"<img src='data:image/png;base64,{b64}' alt='{path.stem}' style='width:100%;border-radius:10px;border:1px solid rgba(56,189,248,0.18);margin-bottom:10px;'/>{cap_html}",
        unsafe_allow_html=True,
    )


DEMO_DATA_DIR = PROJECT_ROOT / "demo_data"
DEMO_ALERTS_PATH = DEMO_DATA_DIR / "alerts_top100_with_shap.parquet"
DEMO_EDGES_PATH = DEMO_DATA_DIR / "alert_edges_sample.parquet"


def resolve_demo_paths() -> tuple[Path, Path, str]:
    """Use full local output when present; fall back to compact demo_data/ online."""
    if ALERTS_WITH_SHAP_PATH.exists():
        return ALERTS_WITH_SHAP_PATH, ALERT_EDGES_PATH, "Local pipeline output"
    return DEMO_ALERTS_PATH, DEMO_EDGES_PATH, "Compact online demo (demo_data/)"


@st.cache_data(show_spinner=False)
def load_alerts(alerts_path_str: str) -> pd.DataFrame:
    df = pd.read_parquet(alerts_path_str)
    df["risk_score"] = df["risk_score"].astype(float)
    df["account_str"] = df["account"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_edges(edges_path_str: str) -> pd.DataFrame:
    p = Path(edges_path_str)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


@st.cache_data(show_spinner=False)
def load_reports() -> tuple[dict, dict]:
    p5 = json.loads((PHASE5_REPORT_DIR / "phase5_test_report.json").read_text(encoding="utf-8"))
    p6 = json.loads((PHASE6_REPORT_DIR / "phase6_shap_summary.json").read_text(encoding="utf-8"))
    return p5, p6


def _score_color(score: float) -> str:
    if score >= 80:
        return "#f43f5e"
    if score >= 50:
        return "#f59e0b"
    if score >= 20:
        return "#38bdf8"
    return "#34d399"


def _render_shap_bar_chart(reasons_up: list[dict], reasons_down: list[dict]) -> plt.Figure:
    items = list(reasons_up) + list(reasons_down)
    items.sort(key=lambda x: x["shap"])
    labels = [it["feature"] for it in items]
    values = [it["shap"] for it in items]
    colors = ["#f43f5e" if v > 0 else "#10b981" for v in values]

    fig, ax = plt.subplots(figsize=(7.5, max(2.8, 0.52 * len(items))), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    ax.barh(labels, values, color=colors, edgecolor="none", height=0.62)
    ax.axvline(0.0, color="#64748b", linewidth=1.0)
    ax.set_xlabel("SHAP impact (log-odds) — Red pushes risk UP, Green lowers risk", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#e2e8f0", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#334155")
    ax.grid(axis="x", color="#334155", alpha=0.35, linestyle="--")
    fig.tight_layout()
    return fig


def main() -> None:
    alerts_path, edges_path, data_source_label = resolve_demo_paths()
    if not alerts_path.exists():
        st.error(
            "Pre-scored alerts file not found in either `data/processed/` or `demo_data/`. "
            "Run `python3 -m src.explainer` first."
        )
        return

    alerts = load_alerts(str(alerts_path))
    edges = load_edges(str(edges_path))
    p5, p6 = load_reports()

    # Header banner
    st.markdown(
        """
        <div class="mh-banner">
            <div class="mh-title">🛡️ MULE-HUNTER <span class="mh-badge">SYNTHETIC DATA DEMO</span></div>
            <div class="mh-sub">
                AI-powered anti-money-laundering alert triage using <b>SAML-D</b> (synthetic, CC BY-NC-SA 4.0).
                Risk scores (0–100) are <b>ranking scores</b>, not proven probabilities of crime. Never upload real customer data.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar controls
    with st.sidebar:
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Choose view",
            ["Alert List", "Account Page", "Money Map", "Results & Model"],
            label_visibility="collapsed",
        )
        st.divider()

        dates = sorted(alerts["date"].unique(), reverse=True)
        selected_date = st.selectbox("Alert Date (TEST period)", dates, index=0)
        top_k = st.slider("Show Top-K Alerts/Day", min_value=10, max_value=100, value=50, step=10)
        min_score = st.slider("Minimum Risk Score", min_value=0, max_value=95, value=0, step=5)
        search_acct = st.text_input("Filter Account ID (contains)", value="").strip()
        show_truth = st.toggle(
            "Show synthetic ground-truth label",
            value=True,
            help="Post-hoc SAML-D label for learning only. The model NEVER saw this column.",
        )

        st.divider()
        st.caption(
            f"Source: **{data_source_label}**\n\n"
            "Dataset: **SAML-D** (9.5M synthetic tx, 0.1039% suspicious)\n\n"
            "Model: **LightGBM** (`lgb_unweighted`, 62 past-only features)\n\n"
            "Test period: `2023-07-07` → `2023-08-23` (48 days)"
        )

    # Filtered daily slice
    day_df = alerts[(alerts["date"] == selected_date) & (alerts["rank_in_day"] <= top_k)].copy()
    day_df = day_df[day_df["risk_score"] >= min_score]
    if search_acct:
        day_df = day_df[day_df["account_str"].str.contains(search_acct, na=False)]
    day_df = day_df.sort_values("rank_in_day")

    # Shared alert selector for Account Page & Money Map
    def _pick_alert_row() -> pd.Series | None:
        if day_df.empty:
            st.warning("No alerts match the current filters. Try lowering Minimum Risk Score or clearing the search.")
            return None
        options = list(day_df.index)
        default_idx = 0
        if "selected_alert_key" in st.session_state:
            key = st.session_state["selected_alert_key"]
            matches = [i for i, idx in enumerate(options) if (day_df.loc[idx, "date"], int(day_df.loc[idx, "account"])) == key]
            if matches:
                default_idx = matches[0]

        chosen_idx = st.selectbox(
            "Select flagged account for this date",
            options,
            index=default_idx,
            format_func=lambda i: (
                f"#{int(day_df.loc[i, 'rank_in_day'])}  |  Acct {day_df.loc[i, 'account_str']}  |  "
                f"Score {day_df.loc[i, 'risk_score']:.1f}/100"
                + (
                    f"  |  {'TRUE MULE' if day_df.loc[i, LABEL_COL] == 1 else 'Normal'}"
                    if show_truth
                    else ""
                )
            ),
        )
        row = day_df.loc[chosen_idx]
        st.session_state["selected_alert_key"] = (row["date"], int(row["account"]))
        return row

    # ---------------- PAGE 1: ALERT LIST ----------------
    if page == "Alert List":
        st.subheader(f"📋 Daily Ranked Alert Queue — {selected_date}")

        n_shown = len(day_df)
        n_high = int((day_df["risk_score"] >= 80).sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Alerts Shown", f"{n_shown:,}")
        c2.metric("High Risk (≥ 80)", f"{n_high:,}")
        c3.metric("Top Score Today", f"{day_df['risk_score'].max():.1f}" if n_shown else "—")
        if show_truth:
            n_tp = int(day_df[LABEL_COL].sum())
            n_fa = n_shown - n_tp
            fa_ratio = f"{n_fa / n_tp:.2f}" if n_tp > 0 else "—"
            c4.metric("True Catches", f"{n_tp}", f"{fa_ratio} FA/catch")
        else:
            c4.metric("Median Score", f"{day_df['risk_score'].median():.1f}" if n_shown else "—")

        st.caption(
            "Every row is one **(account, day)** alert ranked by risk score (0–100). "
            "Plain-English reasons come from **SHAP** on strictly past-only clues."
        )

        fb_df = get_all_feedback_df()
        fb_map = {
            (str(r.alert_date), int(r.account)): str(r.decision).upper()
            for r in fb_df.itertuples(index=False)
        }
        day_df["analyst_status"] = [
            fb_map.get((str(d), int(a)), "Pending")
            for d, a in zip(day_df["date"], day_df["account"])
        ]

        display_cols = [
            "rank_in_day",
            "account_str",
            "risk_score",
            "analyst_status",
            "summary_reason",
            "total_tx_1d",
            "total_amt_1d",
        ]
        rename_map = {
            "rank_in_day": "Rank",
            "account_str": "Account ID",
            "risk_score": "Risk Score (0-100)",
            "analyst_status": "Analyst Review",
            "summary_reason": "Main Warning Signs (SHAP)",
            "total_tx_1d": "Tx Today",
            "total_amt_1d": "Volume Today",
        }
        if show_truth:
            display_cols += [LABEL_COL, TYPOLOGY_COL]
            rename_map[LABEL_COL] = "Synthetic Label"
            rename_map[TYPOLOGY_COL] = "Typology (post-hoc)"

        table_df = day_df[display_cols].rename(columns=rename_map).copy()
        table_df["Risk Score (0-100)"] = table_df["Risk Score (0-100)"].round(1)
        table_df["Volume Today"] = table_df["Volume Today"].round(2)
        if show_truth:
            table_df["Synthetic Label"] = table_df["Synthetic Label"].map({1: "Suspicious", 0: "Normal"})

        st.dataframe(
            table_df,
            width="stretch",
            hide_index=True,
            height=460,
        )

        st.info(
            "💡 **Tip:** Switch to **Account Page** or **Money Map** in the left sidebar "
            "to inspect the full SHAP explanation and directed transaction flow for any account."
        )

    # ---------------- PAGE 2: ACCOUNT PAGE ----------------
    elif page == "Account Page":
        st.subheader(f"🔍 Account Investigation — {selected_date}")
        row = _pick_alert_row()
        if row is None:
            return

        score = float(row["risk_score"])
        color = _score_color(score)
        reasons_up = json.loads(row["top_reasons_up_json"])
        reasons_down = json.loads(row["top_reasons_down_json"])

        left, right = st.columns([1.15, 1.85])
        with left:
            truth_html = ""
            if show_truth:
                lbl_txt = "Suspicious (true mule)" if int(row[LABEL_COL]) == 1 else "Normal (false alarm)"
                lbl_col = "#f43f5e" if int(row[LABEL_COL]) == 1 else "#10b981"
                truth_html = (
                    f"<div style='margin-top:10px; font-size:0.85rem; color:{lbl_col};'>"
                    f"<b>Post-hoc synthetic label:</b> {lbl_txt} — <i>{row[TYPOLOGY_COL]}</i></div>"
                )
            st.markdown(
                f"""
                <div class="mh-card">
                    <div style="color:#94a3b8; font-size:0.8rem; letter-spacing:1px;">ACCOUNT {row['account_str']} • RANK #{int(row['rank_in_day'])}</div>
                    <div class="mh-score-big" style="color:{color}; margin-top:6px;">{score:.1f}<span style="font-size:1.2rem; color:#94a3b8;"> / 100</span></div>
                    <div style="color:#cbd5e1; font-size:0.82rem; margin-top:4px;">Ranking score (not proven probability of crime)</div>
                    {truth_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### 🚩 Top Warning Signs (Push Risk Up)")
            if reasons_up:
                for it in reasons_up:
                    st.markdown(f"- **+{it['shap']:.2f}** — {it['reason']}")
            else:
                st.write("No strong risk-increasing factors.")

            st.markdown("#### 🟢 Top Calming Factors (Lower Risk)")
            if reasons_down:
                for it in reasons_down:
                    st.markdown(f"- **{it['shap']:.2f}** — {it['reason']}")
            else:
                st.write("No major calming factors.")

            st.markdown("#### ✍️ Analyst Review (Saved to SQLite)")
            existing = get_feedback(str(row["date"]), int(row["account"]))
            decision_opts = ["real", "false", "unsure"]
            default_dec_idx = (
                decision_opts.index(existing["decision"])
                if existing and existing["decision"] in decision_opts
                else 0
            )
            with st.form(key=f"fb_form_{row['date']}_{int(row['account'])}"):
                choice = st.radio(
                    "Decision",
                    decision_opts,
                    index=default_dec_idx,
                    horizontal=True,
                    format_func=lambda d: {"real": "Real mule", "false": "False alarm", "unsure": "Unsure"}[d],
                )
                note = st.text_input(
                    "Short note (optional)",
                    value=existing["note"] if existing else "",
                    placeholder="e.g. Verified merchant payouts / rapid cash-out",
                )
                if st.form_submit_button("Save Decision"):
                    existing = save_feedback(
                        alert_date=str(row["date"]),
                        account=int(row["account"]),
                        decision=choice,
                        note=note,
                        risk_score=score,
                    )
                    st.success(f"Saved **{choice.upper()}** to `data/feedback.db`.")
            if existing:
                st.caption(
                    f"Latest saved: **{existing['decision'].upper()}** at `{existing['decided_at_utc']}`"
                )
            else:
                st.caption("No analyst decision saved yet for this account-day.")

        with right:
            st.markdown("#### SHAP Reason Breakdown")
            fig = _render_shap_bar_chart(reasons_up, reasons_down)
            _show_figure_inline(fig, alt="SHAP reason breakdown")

            st.markdown("#### Key Behavioral Clues (Past-Only ≤ End of Day)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unique Senders (1d)", f"{int(row['unique_senders_1d'])}")
            m2.metric("Unique Receivers (1d)", f"{int(row['unique_receivers_1d'])}")
            m3.metric("Pass-Through (1d)", f"{row['passthrough_ratio_1d'] * 100:.0f}%")
            m4.metric("Pass-Through (7d)", f"{row['passthrough_ratio_7d'] * 100:.0f}%")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("New Senders (1d)", f"{int(row['new_senders_1d'])}")
            m6.metric("New Receivers (1d)", f"{int(row['new_receivers_1d'])}")
            m7.metric("Burst vs 7d (tx)", f"{row['tx_burst_ratio_vs_7d']:.1f}×")
            m8.metric("Cash Ratio (1d)", f"{row['cash_tx_ratio_1d'] * 100:.0f}%")

        st.markdown("#### Recent Local Transactions (Past ≤ Alert Day)")
        if not edges.empty:
            local_tx = edges[
                (edges["alert_day_idx"] == int(row["day_idx"]))
                & (edges["alert_account"] == int(row["account"]))
            ].copy()
            if not local_tx.empty:
                local_tx["Direction"] = np.where(
                    local_tx["Receiver_account"] == int(row["account"]), "IN ←", "OUT →"
                )
                tx_cols = [
                    "timestamp", "Direction", "Sender_account", "Receiver_account",
                    "Amount", "Payment_currency", "Received_currency",
                    "Sender_bank_location", "Receiver_bank_location", "Payment_type",
                ]
                if show_truth:
                    tx_cols.append(LABEL_COL)
                local_tx = local_tx.sort_values("timestamp", ascending=False)[tx_cols]
                local_tx["Amount"] = local_tx["Amount"].round(2)
                st.dataframe(local_tx, width="stretch", hide_index=True, height=280)
            else:
                st.write("No local edges cached for this alert.")

    # ---------------- PAGE 3: MONEY MAP ----------------
    elif page == "Money Map":
        st.subheader(f"🕸️ Money Map (Small NetworkX Subgraph) — {selected_date}")
        row = _pick_alert_row()
        if row is None:
            return

        max_nodes = st.slider("Max accounts shown in graph", min_value=8, max_value=35, value=24, step=2)
        if edges.empty:
            st.warning("Money Map edge cache is empty.")
            return

        local_tx = edges[
            (edges["alert_day_idx"] == int(row["day_idx"]))
            & (edges["alert_account"] == int(row["account"]))
        ].copy()

        G, gstats = build_ego_graph(local_tx, focus_account=int(row["account"]), max_nodes=max_nodes)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accounts Shown", f"{gstats['nodes']}")
        c2.metric("Edges (Unique Links)", f"{gstats['edges']}")
        c3.metric("Total Inflow (local)", f"{gstats['incoming_total']:,.0f}")
        c4.metric("Total Outflow (local)", f"{gstats['outgoing_total']:,.0f}")

        fig = render_money_map_figure(
            G,
            focus_account=int(row["account"]),
            title=f"Account {row['account_str']}  |  Risk Score {row['risk_score']:.1f}/100  |  {selected_date} (≤ 2-day local flow)",
        )
        _show_figure_inline(fig, alt="NetworkX money map")

        st.caption(
            "Only a small local subgraph (≤ 35 accounts) around the flagged account is plotted so money flows stay readable. "
            "Edge labels show total amount (and transfer count if > 1)."
        )

    # ---------------- PAGE 4: RESULTS & MODEL ----------------
    elif page == "Results & Model":
        st.subheader("📊 Final Evaluation Results (Untouched TEST Set)")
        st.caption(
            f"Test period: `{p5['test_date_range']}` (48 days, 1,208,323 account-days, 2,992 positive account-days). "
            "We **never** report accuracy because flagging nothing would look ~99.8% accurate!"
        )

        tr = p5["test_results"]
        lgb_m = tr["lgbm_final"]
        rule_m = tr["rule_combined"]
        bin_m = tr["rule_binary"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("LightGBM PR-AUC", f"{lgb_m['pr_auc']:.4f}", f"vs {rule_m['pr_auc']:.4f} rule")
        c2.metric("Daily Recall@50", f"{lgb_m['at_k']['top_50']['mean_daily_recall'] * 100:.1f}%", f"{lgb_m['at_k']['top_50']['false_alarms_per_true_catch']} FA/catch")
        c3.metric("Daily Recall@100", f"{lgb_m['at_k']['top_100']['mean_daily_recall'] * 100:.1f}%", f"{lgb_m['at_k']['top_100']['false_alarms_per_true_catch']} FA/catch")
        c4.metric("Daily Recall@500", f"{lgb_m['at_k']['top_500']['mean_daily_recall'] * 100:.1f}%", f"{lgb_m['at_k']['top_500']['false_alarms_per_true_catch']} FA/catch")

        st.markdown("#### Model vs Simple Rule Baseline")
        comp_df = pd.DataFrame(
            [
                {
                    "System": "Binary Mule Rule (yes/no)",
                    "PR-AUC": "—",
                    "Lift vs Random": "—",
                    "R@50 (FA/catch)": f"{bin_m['recall']:.3f} ({bin_m['false_alarms_per_true_catch']})",
                    "R@100 (FA/catch)": "—",
                    "R@500 (FA/catch)": "—",
                },
                {
                    "System": "Combined Rule Score (0-100)",
                    "PR-AUC": f"{rule_m['pr_auc']:.4f}",
                    "Lift vs Random": f"{rule_m['pr_auc_lift_vs_random']}×",
                    "R@50 (FA/catch)": f"{rule_m['at_k']['top_50']['mean_daily_recall']:.3f} ({rule_m['at_k']['top_50']['false_alarms_per_true_catch']})",
                    "R@100 (FA/catch)": f"{rule_m['at_k']['top_100']['mean_daily_recall']:.3f} ({rule_m['at_k']['top_100']['false_alarms_per_true_catch']})",
                    "R@500 (FA/catch)": f"{rule_m['at_k']['top_500']['mean_daily_recall']:.3f} ({rule_m['at_k']['top_500']['false_alarms_per_true_catch']})",
                },
                {
                    "System": "LightGBM (62 past-only features)",
                    "PR-AUC": f"{lgb_m['pr_auc']:.4f}",
                    "Lift vs Random": f"{lgb_m['pr_auc_lift_vs_random']}×",
                    "R@50 (FA/catch)": f"{lgb_m['at_k']['top_50']['mean_daily_recall']:.3f} ({lgb_m['at_k']['top_50']['false_alarms_per_true_catch']})",
                    "R@100 (FA/catch)": f"{lgb_m['at_k']['top_100']['mean_daily_recall']:.3f} ({lgb_m['at_k']['top_100']['false_alarms_per_true_catch']})",
                    "R@500 (FA/catch)": f"{lgb_m['at_k']['top_500']['mean_daily_recall']:.3f} ({lgb_m['at_k']['top_500']['false_alarms_per_true_catch']})",
                },
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            _show_png_inline(PHASE5_REPORT_DIR / "pr_curve_test.png", caption="Precision-Recall Curve (TEST)")
        with col_b:
            _show_png_inline(PHASE5_REPORT_DIR / "daily_recall_test.png", caption="Daily Recall@K Across TEST Days")

        col_c, col_d = st.columns(2)
        with col_c:
            _show_png_inline(PHASE5_REPORT_DIR / "recall_by_typology_test.png", caption="Recall@100 by All 17 Suspicious Typologies")
        with col_d:
            _show_png_inline(PHASE5_REPORT_DIR / "holdout_scatter_gather.png", caption="Held-Out Typology Test: Scatter-Gather")

        ho = p5["holdout_experiment"]
        seen = ho["seen_typology_test_result"]
        held = ho["heldout_typology_test_result"]
        st.warning(
            f"**Held-Out Typology Check (`{ho['heldout_typology']}`):** "
            f"Removed `{ho['removed_from_train_pos_account_days']}` train + `{ho['removed_from_val_pos_account_days']}` val positive rows. "
            f"Test R@100 went from **{seen['recall_at_100']*100:.1f}% → {held['recall_at_100']*100:.1f}%** and "
            f"median score dropped from **{seen['median_score']:.1f} → {held['median_score']:.1f}**."
        )

        st.markdown("#### Global SHAP Feature Importance (Top-100 Daily Test Alerts)")
        _show_png_inline(
            PHASE6_REPORT_DIR / "shap_global_importance.png",
            caption=f"Top SHAP drivers (base value = {p6['shap_base_value']:.3f}, max additivity error = {p6['shap_max_additivity_error']})",
        )

        st.markdown("#### All 17 Suspicious Typologies (TEST Table)")
        st.dataframe(pd.DataFrame(p5["typology_breakdown_lgbm"]), width="stretch", hide_index=True)

        # Phase 8: Monitoring, Drift, Delayed Labels & Feedback Store
        st.markdown("#### 🔄 Monitoring, Drift & Delayed-Label Retraining (Phase 8)")
        p8_path = PHASE8_REPORT_DIR / "phase8_monitoring_report.json"
        if p8_path.exists():
            p8 = json.loads(p8_path.read_text(encoding="utf-8"))
            sd = p8["drift_checks"]["score_drift_val_vs_test"]
            f_counts = get_feedback_counts()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Score Drift PSI (VAL→TEST)", f"{sd['psi']:.4f}", sd["status"].replace("_", " "))
            k2.metric("Saved Feedback (Total)", f"{f_counts['total']}")
            k3.metric("Marked Real / False", f"{f_counts['real']} / {f_counts['false']}")
            k4.metric("Marked Unsure", f"{f_counts['unsure']}")

            mc1, mc2 = st.columns(2)
            with mc1:
                _show_png_inline(PHASE8_REPORT_DIR / "drift_psi_top_features.png", caption="Feature PSI Drift (TRAIN vs TEST)")
            with mc2:
                _show_png_inline(PHASE8_REPORT_DIR / "monthly_retraining_comparison.png", caption="Frozen vs Monthly Retrained (28-day label delay)")
        else:
            st.caption("Run `python3 -m src.monitoring` to populate Phase 8 drift and retraining charts.")

        st.info(
            "**Honest limits:** SAML-D is **synthetic**, so real bank performance will be much lower than `0.876` PR-AUC. "
            "Criminals adapt to evade detection, confirmed labels arrive weeks late, and honest shops or charities can resemble mules — "
            "a human investigator must always make the final decision."
        )


if __name__ == "__main__":
    main()
