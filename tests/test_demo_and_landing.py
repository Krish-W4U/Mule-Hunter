"""Tests for Phase 9 compact online demo bundle, landing page, and README honesty."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT_ROOT / "demo_data"
INDEX_HTML = PROJECT_ROOT / "index.html"
README_MD = PROJECT_ROOT / "README.md"


def test_demo_bundle_exists_and_is_small() -> None:
    alerts_p = DEMO_DIR / "alerts_top100_with_shap.parquet"
    edges_p = DEMO_DIR / "alert_edges_sample.parquet"
    attr_p = DEMO_DIR / "ATTRIBUTION.md"
    assert alerts_p.exists() and edges_p.exists() and attr_p.exists()

    total_mb = (alerts_p.stat().st_size + edges_p.stat().st_size) / (1024**2)
    assert total_mb < 5.0, f"Demo bundle too large for free hosting: {total_mb:.2f} MB"

    df = pd.read_parquet(alerts_p)
    assert len(df) == 4_800
    assert (df["risk_score"] >= 0.0).all() and (df["risk_score"] <= 100.0).all()
    assert df["summary_reason"].notna().all()

    attr_text = attr_p.read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in attr_text
    assert "synthetic" in attr_text.lower()


def test_index_html_updated_honestly() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "--neon-purple:" in html
    assert "SYNTHETIC DATA DEMO" in html
    assert "CC BY-NC-SA 4.0" in html
    assert "Krish-W4U/Mule-Hunter" in html
    assert "0.876" in html
    assert "90.3%" in html
    # Old placeholder claims must be gone
    assert "94.7%" not in html
    assert "20,000+" not in html
    assert "ACX-7843921" not in html


def test_readme_documents_synthetic_data_and_limits() -> None:
    readme = README_MD.read_text(encoding="utf-8")
    assert "synthetic" in readme.lower()
    assert "CC BY-NC-SA 4.0" in readme
    assert "0.876007" in readme
    assert "Scatter-Gather" in readme
    assert "past_in_tx_cum" in readme
    assert "Never upload real customer data" in readme
