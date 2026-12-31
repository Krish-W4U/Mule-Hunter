"""Central paths, verified SAML-D schema constants, and shared settings."""

from pathlib import Path

# Project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PHASE1_REPORT_DIR = REPORTS_DIR / "phase1"

RAW_CSV_PATH = DATA_DIR / "SAML-D.csv"
PROCESSED_PARQUET_PATH = DATA_DIR / "processed" / "saml_d.parquet"

# Verified directly from SAML-D.csv header on disk
RAW_COLUMNS = [
    "Time",
    "Date",
    "Sender_account",
    "Receiver_account",
    "Amount",
    "Payment_currency",
    "Received_currency",
    "Sender_bank_location",
    "Receiver_bank_location",
    "Payment_type",
    "Is_laundering",
    "Laundering_type",
]

# Columns that must NEVER be passed as features into any ML model
LABEL_COL = "Is_laundering"
TYPOLOGY_COL = "Laundering_type"
FORBIDDEN_MODEL_INPUTS = frozenset({LABEL_COL, TYPOLOGY_COL})

# Low-cardinality text columns converted to pandas 'category' on load
CATEGORICAL_COLUMNS = [
    "Payment_currency",
    "Received_currency",
    "Sender_bank_location",
    "Receiver_bank_location",
    "Payment_type",
    "Laundering_type",
]

# Account identifier columns
ACCOUNT_COLUMNS = ["Sender_account", "Receiver_account"]

# Chunk size tuned for a 16 GB RAM laptop (500k rows ≈ 60-100 MB per chunk)
DEFAULT_CHUNK_SIZE = 500_000
