"""Central project configuration — single source of truth for paths and parameters."""

from pathlib import Path


# === Project Root & Core Directories ===
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "rawdata"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_CSV_DIR = OUTPUTS_DIR / "eda_csv"
EDA_EXPORT_DIR = OUTPUTS_DIR / "eda_export"
EDA_PLOTS_DIR = OUTPUTS_DIR / "eda_plots"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# === Raw Kaggle M5 CSV Files ===
RAW_SALES_FILE = RAW_DATA_DIR / "sales_train_evaluation.csv"
RAW_CALENDAR_FILE = RAW_DATA_DIR / "calendar.csv"
RAW_PRICES_FILE = RAW_DATA_DIR / "sell_prices.csv"

# === Processed Parquet Artifacts ===
FULL_PARQUET_PATH = PROCESSED_DATA_DIR / "m5_full_merged.parquet"
WORKING_PARQUET_PATH = PROCESSED_DATA_DIR / "m5_working_subset.parquet"
FEATURES_PARQUET_PATH = PROCESSED_DATA_DIR / "m5_features.parquet"
PARQUET_COMPRESSION = "snappy"
PARQUET_PARTITION_COL = "dept_id"

# === PySpark Local Settings (Tuned for 16 GB RAM) ===
SPARK_MASTER = "local[*]"
SPARK_DRIVER_MEMORY = "8g"
SPARK_SHUFFLE_PARTITIONS = 28
SPARK_LOG_LEVEL = "WARN"

# === Working Subset Percentile Stratification Scope ===
NUM_VOLUME_QUARTILES = 4
ITEMS_PER_QUARTILE = 5
RANDOM_SEED = 42

# === EDA & Bullwhip Risk Thresholds (Syntetos-Boylan) ===
ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49
SEASONAL_DECOMPOSE_PERIOD = 7
SEASONAL_DECOMPOSE_WINDOW_DAYS = 180
ACF_PACF_LAGS = 50
PLOT_DPI = 150

# === Expected M5 Schema for DQ Validation ===
EXPECTED_M5_DTYPES: dict[str, str] = {
    "id": "string",
    "item_id": "string",
    "dept_id": "string",
    "cat_id": "string",
    "store_id": "string",
    "state_id": "string",
    "d": "string",
    "sales": "int",
    "date": "date",
    "wm_yr_wk": "int",
    "weekday": "string",
    "wday": "int",
    "month": "int",
    "year": "int",
    "event_name_1": "string",
    "event_type_1": "string",
    "event_name_2": "string",
    "event_type_2": "string",
    "snap_CA": "int",
    "snap_TX": "int",
    "snap_WI": "int",
    "sell_price": "double",
}

# === Standardized Logging Format ===
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
