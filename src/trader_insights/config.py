from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

DEFAULT_SENTIMENT_PATH = RAW_DATA_DIR / "fear_greed_index.csv"
DEFAULT_TRADES_PATH = RAW_DATA_DIR / "historical_data.csv"

ORDERED_SENTIMENT_BUCKETS = ["Fear", "Neutral", "Greed"]
