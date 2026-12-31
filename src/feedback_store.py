"""SQLite store for human analyst alert decisions (Phase 8).

In real banking AML, an investigator reviews each top alert and marks it:
- 'real'   -> confirmed suspicious / escalated
- 'false'  -> honest customer / false alarm
- 'unsure' -> needs more information or delayed confirmation

Those confirmed decisions are saved durably in SQLite and can be folded into
future monthly retraining rounds once confirmed labels mature.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_DIR

DEFAULT_FEEDBACK_DB_PATH = DATA_DIR / "feedback.db"
VALID_DECISIONS = frozenset({"real", "false", "unsure"})


def init_db(db_path: Path = DEFAULT_FEEDBACK_DB_PATH) -> None:
    """Create the feedback table if it does not exist yet."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                alert_date TEXT NOT NULL,
                account INTEGER NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('real', 'false', 'unsure')),
                note TEXT NOT NULL DEFAULT '',
                analyst TEXT NOT NULL DEFAULT 'demo_analyst',
                risk_score REAL,
                model_version TEXT NOT NULL DEFAULT 'lgb_unweighted',
                decided_at_utc TEXT NOT NULL,
                PRIMARY KEY (alert_date, account)
            )
            """
        )
        conn.commit()


def save_feedback(
    alert_date: str,
    account: int,
    decision: str,
    note: str = "",
    analyst: str = "demo_analyst",
    risk_score: float | None = None,
    model_version: str = "lgb_unweighted",
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, Any]:
    """Insert or update an analyst decision for one (alert_date, account)."""
    clean_decision = decision.strip().lower()
    if clean_decision not in VALID_DECISIONS:
        raise ValueError(
            f"Invalid decision {decision!r}. Must be one of {sorted(VALID_DECISIONS)}."
        )
    init_db(db_path)
    ts_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO feedback (
                alert_date, account, decision, note, analyst,
                risk_score, model_version, decided_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(alert_date, account) DO UPDATE SET
                decision = excluded.decision,
                note = excluded.note,
                analyst = excluded.analyst,
                risk_score = excluded.risk_score,
                model_version = excluded.model_version,
                decided_at_utc = excluded.decided_at_utc
            """,
            (
                str(alert_date),
                int(account),
                clean_decision,
                str(note).strip(),
                str(analyst).strip() or "demo_analyst",
                None if risk_score is None else float(risk_score),
                str(model_version),
                ts_utc,
            ),
        )
        conn.commit()

    return {
        "alert_date": str(alert_date),
        "account": int(account),
        "decision": clean_decision,
        "note": str(note).strip(),
        "analyst": str(analyst).strip() or "demo_analyst",
        "risk_score": risk_score,
        "model_version": str(model_version),
        "decided_at_utc": ts_utc,
    }


def get_feedback(
    alert_date: str,
    account: int,
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch the latest saved analyst decision for one (alert_date, account)."""
    if not db_path.exists():
        return None
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM feedback WHERE alert_date = ? AND account = ?",
            (str(alert_date), int(account)),
        ).fetchone()
    return dict(row) if row is not None else None


def get_all_feedback_df(db_path: Path = DEFAULT_FEEDBACK_DB_PATH) -> pd.DataFrame:
    """Return all saved analyst decisions as a pandas DataFrame."""
    cols = [
        "alert_date",
        "account",
        "decision",
        "note",
        "analyst",
        "risk_score",
        "model_version",
        "decided_at_utc",
    ]
    if not db_path.exists():
        return pd.DataFrame(columns=cols)
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM feedback ORDER BY decided_at_utc DESC",
            conn,
        )
    return df


def get_feedback_counts(db_path: Path = DEFAULT_FEEDBACK_DB_PATH) -> dict[str, int]:
    """Return total and per-decision counts."""
    counts = {"total": 0, "real": 0, "false": 0, "unsure": 0}
    if not db_path.exists():
        return counts
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT decision, COUNT(*) FROM feedback GROUP BY decision"
        ).fetchall()
    for decision, n in rows:
        counts[str(decision)] = int(n)
        counts["total"] += int(n)
    return counts
