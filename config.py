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
SUPPLY_CHAIN_CONFIG_PATH = PROJECT_ROOT / "supply_chain_config.json"

# === Raw Kaggle M5 CSV Files ===
RAW_SALES_FILE = RAW_DATA_DIR / "sales_train_evaluation.csv"
RAW_CALENDAR_FILE = RAW_DATA_DIR / "calendar.csv"
RAW_PRICES_FILE = RAW_DATA_DIR / "sell_prices.csv"

# === Processed Parquet Artifacts ===
FULL_PARQUET_PATH = PROCESSED_DATA_DIR / "m5_full_merged.parquet"
WORKING_PARQUET_PATH = PROCESSED_DATA_DIR / "m5_working_subset.parquet"
TRAIN_RAW_PARQUET_PATH = PROCESSED_DATA_DIR / "train_raw.parquet"
VAL_RAW_PARQUET_PATH = PROCESSED_DATA_DIR / "val_raw.parquet"
TEST_RAW_PARQUET_PATH = PROCESSED_DATA_DIR / "test_raw.parquet"
TRAIN_FEATURES_PARQUET_PATH = PROCESSED_DATA_DIR / "train_features.parquet"
VAL_FEATURES_PARQUET_PATH = PROCESSED_DATA_DIR / "val_features.parquet"
TEST_FEATURES_PARQUET_PATH = PROCESSED_DATA_DIR / "test_features.parquet"
VAL_PREDICTIONS_PARQUET_PATH = PROCESSED_DATA_DIR / "val_predictions.parquet"
TEST_PREDICTIONS_PARQUET_PATH = PROCESSED_DATA_DIR / "test_predictions.parquet"
DIGITAL_TWIN_DEMAND_FEED_PATH = PROCESSED_DATA_DIR / "digital_twin_demand_feed.parquet"
SKU_RISK_PROFILE_PATH = PROCESSED_DATA_DIR / "sku_risk_profile.parquet"
STRING_INDEXER_MODEL_PATH = MODELS_DIR / "feature_string_indexer"
XGB_FULL_MODEL_PATH = MODELS_DIR / "xgb_full_model.json"
XGB_LEAN_MODEL_PATH = MODELS_DIR / "xgb_lean_model.json"
XGB_BEST_MODEL_PATH = MODELS_DIR / "xgb_best_model.json"
PARQUET_COMPRESSION = "snappy"
PARQUET_PARTITION_COL = "dept_id"

# === Chronological Train / Validation / Test Split (M5 28-day Val & Test) ===
VAL_START_DATE = "2016-03-28"
TEST_START_DATE = "2016-04-25"
HISTORY_CONTEXT_START_DATE = "2015-02-01"

# === Feature Engineering Parameters ===
TREND_WINDOW_DAYS = 28
RESIDUAL_ROLLING_WINDOWS = [3, 7, 14, 28]
ITEM_RESIDUAL_LAGS = [7, 14, 28, 182, 364]
CATEGORY_SALES_LAGS = [7, 14, 28, 182, 364]
EVENT_LOOKAHEAD_DAYS = 10
CATEGORICAL_FEATURE_COLS = ["cat_id", "dept_id", "store_id", "state_id", "event_name"]

# === Model Training Feature Lists & XGBoost Hyperparameters ===
TARGET_COL = "residuals"
FULL_FEATURE_COLS = [
    "residuals_3_days",
    "residuals_7_days",
    "residuals_14_days",
    "residuals_28_days",
    "residuals_7_days_lag",
    "residuals_14_days_lag",
    "residuals_28_days_lag",
    "residuals_182_days_lag",
    "residuals_364_days_lag",
    "cat_sales_7d_lag",
    "cat_sales_14d_lag",
    "cat_sales_28d_lag",
    "cat_sales_182d_lag",
    "cat_sales_364d_lag",
    "sell_price",
    "price_change_pct",
    "year",
    "month",
    "week",
    "day",
    "day_of_week",
    "quarter",
    "is_event",
    "event_in_10_days",
    "snap_active",
    "cat_id_index",
    "dept_id_index",
    "store_id_index",
    "state_id_index",
    "event_name_index",
]

LEAN_FEATURE_COLS = [
    "residuals_7_days",
    "residuals_28_days",
    "residuals_7_days_lag",
    "residuals_14_days_lag",
    "residuals_28_days_lag",
    "residuals_182_days_lag",
    "residuals_364_days_lag",
    "cat_sales_7d_lag",
    "sell_price",
    "price_change_pct",
    "week",
    "day",
    "day_of_week",
    "is_event",
    "event_in_10_days",
    "snap_active",
    "cat_id_index",
    "dept_id_index",
    "store_id_index",
    "state_id_index",
    "event_name_index",
]

# === Working Subset Percentile Stratification Scope ===
NUM_VOLUME_QUARTILES = 4
ITEMS_PER_QUARTILE = 5
RANDOM_SEED = 42

# === PySpark Local Settings (Tuned for 16 GB RAM) ===
SPARK_MASTER = "local[*]"
SPARK_DRIVER_MEMORY = "8g"
SPARK_SHUFFLE_PARTITIONS = 28
SPARK_LOG_LEVEL = "WARN"

XGB_PARAMS: dict = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "device": "cuda",
    "early_stopping_rounds": 30,
    "random_state": RANDOM_SEED,
    "eval_metric": "rmse",
}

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

# === Multi-Provider LLM Settings (OpenAI Primary + Google Gemini Backup) ===
DEFAULT_LLM_MODEL = "gpt-4.1"
DEFAULT_PARSER_MODEL = "gpt-4.1-mini"
ADVISOR_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
LLM_MODEL_OPTIONS: dict[str, str] = {
    "gpt-4.1": "OpenAI · gpt-4.1 (Recommended — Best EN/DE)",
    "gpt-4.1-mini": "OpenAI · gpt-4.1-mini (Fast & Low Cost)",
    "gpt-4o": "OpenAI · gpt-4o",
    "gemini-3.5-flash": "Google · gemini-3.5-flash (Backup)",
    "gemini-3.5-flash-lite": "Google · gemini-3.5-flash-lite (Backup)",
    "offline": "Offline · Deterministic Only (No API)",
}
LLM_TIMEOUT_SEC = 20.0
GEMINI_TIMEOUT_MS = 15000
GEMINI_TEMPERATURE = 0.15
DEFAULT_SHOCK_START_DAY = 15
FORECAST_SURGE_THRESHOLD_PCT = 15.0
