"""Small NetworkX ego-network builder for the Mule-Hunter Money Map view.

Why small graphs only?
- Rendering all 855,460 accounts in one graph is unreadable and slow.
- Investigators care about ONE flagged account and the money flowing directly
  into and out of it (max ~35 nodes, capped cleanly).
"""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


def build_ego_graph(
    edges_df: pd.DataFrame,
    focus_account: int,
    max_nodes: int = 30,
) -> tuple[nx.DiGraph, dict[str, Any]]:
    """Build a directed weighted graph around `focus_account` from local edges."""
    G = nx.DiGraph()
    focus_str = str(focus_account)

    if edges_df.empty:
        G.add_node(focus_str, role="focus")
        return G, {
            "nodes": 1,
            "edges": 0,
            "incoming_total": 0.0,
            "outgoing_total": 0.0,
            "unique_senders": 0,
            "unique_receivers": 0,
        }

    # Aggregate parallel transfers between same (sender, receiver) pair
    agg = (
        edges_df.groupby(["Sender_account", "Receiver_account"], as_index=False)
        .agg(
            total_amount=("Amount", "sum"),
            tx_count=("Amount", "count"),
            payment_types=("Payment_type", lambda s: ", ".join(sorted(set(s.astype(str)))[:2])),
        )
        .sort_values("total_amount", ascending=False)
    )

    # Cap total neighbors so the chart stays readable
    selected_rows = []
    seen_nodes = {focus_account}
    for row in agg.itertuples(index=False):
        s, r = int(row.Sender_account), int(row.Receiver_account)
        new_nodes = (0 if s in seen_nodes else 1) + (0 if r in seen_nodes else 1)
        if len(seen_nodes) + new_nodes > max_nodes:
            continue
        seen_nodes.add(s)
        seen_nodes.add(r)
        selected_rows.append(row)

    incoming_set: set[int] = set()
    outgoing_set: set[int] = set()
    in_total = 0.0
    out_total = 0.0

    G.add_node(focus_str, role="focus")
    for row in selected_rows:
        s, r = int(row.Sender_account), int(row.Receiver_account)
        amt = float(row.total_amount)
        cnt = int(row.tx_count)
        if r == focus_account:
            incoming_set.add(s)
            in_total += amt
        if s == focus_account:
            outgoing_set.add(r)
            out_total += amt
        G.add_edge(str(s), str(r), amount=amt, count=cnt, payment_types=row.payment_types)

    both_set = incoming_set & outgoing_set
    for n in G.nodes():
        nid = int(n)
        if nid == focus_account:
            G.nodes[n]["role"] = "focus"
        elif nid in both_set:
            G.nodes[n]["role"] = "reciprocal"
        elif nid in incoming_set:
            G.nodes[n]["role"] = "sender"
        elif nid in outgoing_set:
            G.nodes[n]["role"] = "receiver"
        else:
            G.nodes[n]["role"] = "other"

    stats = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "incoming_total": round(in_total, 2),
        "outgoing_total": round(out_total, 2),
        "unique_senders": len(incoming_set),
        "unique_receivers": len(outgoing_set),
        "reciprocal_neighbors": len(both_set),
    }
    return G, stats


def render_money_map_figure(
    G: nx.DiGraph,
    focus_account: int,
    title: str | None = None,
) -> plt.Figure:
    """Render a clean dark-themed directed money-flow figure using matplotlib."""
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")

    focus_str = str(focus_account)
    if G.number_of_nodes() == 1:
        pos = {focus_str: (0.0, 0.0)}
    else:
        # Place senders on the left, focus in center, receivers on the right (super readable!)
        senders = sorted([n for n, d in G.nodes(data=True) if d.get("role") == "sender"])
        receivers = sorted([n for n, d in G.nodes(data=True) if d.get("role") == "receiver"])
        recip = sorted([n for n, d in G.nodes(data=True) if d.get("role") == "reciprocal"])
        others = sorted([n for n, d in G.nodes(data=True) if d.get("role") == "other"])

        pos: dict[str, tuple[float, float]] = {focus_str: (0.0, 0.0)}

        def _spread_col(nodes: list[str], x_val: float, y_span: float = 0.85) -> None:
            if not nodes:
                return
            if len(nodes) == 1:
                pos[nodes[0]] = (x_val, 0.0)
                return
            ys = np.linspace(y_span, -y_span, len(nodes))
            for node, y_val in zip(nodes, ys):
                pos[node] = (x_val, float(y_val))

        _spread_col(senders, -1.0, 0.85)
        _spread_col(receivers, 1.0, 0.85)
        if recip:
            xs = np.linspace(-0.35, 0.35, len(recip)) if len(recip) > 1 else [0.0]
            for node, x_val in zip(recip, xs):
                pos[node] = (float(x_val), 0.78)
        if others:
            _spread_col(others, 0.0, -0.85)

    role_colors = {
        "focus": "#f43f5e",       # coral/red
        "sender": "#06b6d4",      # cyan
        "receiver": "#a855f7",    # purple
        "reciprocal": "#f59e0b",  # amber
        "other": "#64748b",       # slate
    }
    node_colors = [role_colors.get(G.nodes[n].get("role", "other"), "#64748b") for n in G.nodes()]
    node_sizes = [1700 if n == focus_str else 1250 for n in G.nodes()]

    # Edge widths scaled gently by amount
    amounts = [float(d.get("amount", 1.0)) for _, _, d in G.edges(data=True)]
    max_amt = max(amounts) if amounts else 1.0
    widths = [1.2 + 3.8 * (np.log1p(a) / max(np.log1p(max_amt), 1.0)) for a in amounts]

    if G.number_of_edges() > 0:
        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            edge_color="#38bdf8",
            alpha=0.72,
            width=widths,
            arrows=True,
            arrowsize=16,
            arrowstyle="-|>",
            connectionstyle="arc3,rad=0.10",
            min_source_margin=16,
            min_target_margin=20,
        )
        edge_labels = {}
        for u, v, d in G.edges(data=True):
            amt = float(d["amount"])
            amt_txt = f"{amt / 1000:.1f}k" if amt >= 1000 else f"{amt:.0f}"
            cnt = int(d["count"])
            edge_labels[(u, v)] = f"{amt_txt} ({cnt}x)" if cnt > 1 else amt_txt
        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=edge_labels,
            ax=ax,
            font_size=7.5,
            font_color="#e2e8f0",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#0f172a", "edgecolor": "none", "alpha": 0.85},
            label_pos=0.45,
        )

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#f8fafc",
        linewidths=1.4,
    )

    # Shorten long 10-digit account labels slightly inside nodes for clean visuals
    labels = {
        n: (f"★\n{n[-5:]}" if n == focus_str else n[-5:])
        for n in G.nodes()
    }
    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        ax=ax,
        font_size=8,
        font_weight="bold",
        font_color="#ffffff",
    )

    legend_handles = [
        Patch(facecolor=role_colors["focus"], edgecolor="#fff", label=f"Focus ({focus_str})"),
        Patch(facecolor=role_colors["sender"], edgecolor="#fff", label="Sender → Focus"),
        Patch(facecolor=role_colors["receiver"], edgecolor="#fff", label="Focus → Receiver"),
        Patch(facecolor=role_colors["reciprocal"], edgecolor="#fff", label="Both (Bidirectional)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=4,
        frameon=False,
        labelcolor="#cbd5e1",
        fontsize=8.5,
    )
    ax.set_title(
        title or f"Money Flow Around Account {focus_str} (last 5 digits shown)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")
    fig.tight_layout()
    return fig
