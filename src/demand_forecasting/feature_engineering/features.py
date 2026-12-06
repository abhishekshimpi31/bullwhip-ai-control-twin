"""Chronological Train/Val/Test split and leakage-free feature engineering on Train.

Workflow:
1. Split ``data/processed/m5_working_subset.parquet`` chronologically into:
   - ``data/processed/train_raw.parquet``
   - ``data/processed/val_raw.parquet``
   - ``data/processed/test_raw.parquet``
2. Build all features strictly on ``train_raw`` (filtering pre-launch ``sell_price IS NULL``
   rows so inactive zeros do not distort rolling trends/residuals):
   - Calendar features (US calendar & Sunday sales intact)
   - Unified ``event_name`` (NULL -> ``"No_Event"``), ``is_event``, and ``event_in_10_days``
   - State-matched ``snap_active`` and week-over-week ``price_change_pct``
   - 28-day causal trend & ``residuals`` target + rolling residual averages (3/7/14/28d)
   - Item residual lags & leakage-free category sales lags (7/14/28/182/364d)
   - ``StringIndexer`` categorical encodings fit on Train only (saved to ``models/``)
3. Save ``data/processed/train_features.parquet`` (partitioned by ``dept_id``).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

import config
from src.demand_forecasting.data_loader import create_spark_session, save_parquet
from src.logger import get_logger


logger = get_logger("features")


def split_train_val_test(
    df: DataFrame,
    val_start_date: str = config.VAL_START_DATE,
    test_start_date: str = config.TEST_START_DATE,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Chronologically split working subset into Train, Validation, and Test."""
    train_df = df.filter(F.col("date") < F.lit(val_start_date))
    val_df = df.filter(
        (F.col("date") >= F.lit(val_start_date)) & (F.col("date") < F.lit(test_start_date))
    )
    test_df = df.filter(F.col("date") >= F.lit(test_start_date))
    return train_df, val_df, test_df


def add_calendar_and_event_features(
    df: DataFrame,
    lookahead_days: int = config.EVENT_LOOKAHEAD_DAYS,
) -> DataFrame:
    """Add calendar fields, unified event_name, is_event, event_in_10_days, and snap_active."""
    cal_df = (
        df.select("date", "event_name_1")
        .distinct()
        .withColumn("event_name", F.coalesce(F.col("event_name_1"), F.lit("No_Event")))
        .withColumn(
            "is_event",
            F.when(F.col("event_name_1").isNotNull(), F.lit(1)).otherwise(F.lit(0)),
        )
    )

    ahead_window = Window.orderBy("date").rowsBetween(1, lookahead_days)
    cal_df = cal_df.withColumn(
        "event_in_10_days",
        F.coalesce(F.max("is_event").over(ahead_window), F.lit(0)).cast(T.IntegerType()),
    ).select("date", "event_name", "is_event", "event_in_10_days")

    snap_active = (
        F.when(F.col("state_id") == "CA", F.col("snap_CA"))
        .when(F.col("state_id") == "TX", F.col("snap_TX"))
        .when(F.col("state_id") == "WI", F.col("snap_WI"))
        .otherwise(F.lit(0))
    )

    return (
        df.join(F.broadcast(cal_df), on="date", how="left")
        .withColumn("year", F.year("date"))
        .withColumn("month", F.month("date"))
        .withColumn("week", F.weekofyear("date"))
        .withColumn("day", F.dayofmonth("date"))
        .withColumn("day_of_week", F.dayofweek("date"))
        .withColumn("quarter", F.quarter("date"))
        .withColumn("snap_active", snap_active.cast(T.IntegerType()))
    )


def add_price_features(df: DataFrame) -> DataFrame:
    """Add week-over-week price_change_pct per (store_id, item_id) as a markdown proxy."""
    item_window = Window.partitionBy("store_id", "item_id").orderBy("date")
    prev_week_price = F.lag("sell_price", 7).over(item_window)
    return df.withColumn(
        "price_change_pct",
        F.when(
            prev_week_price.isNotNull() & (prev_week_price > 0),
            (F.col("sell_price") - prev_week_price) / prev_week_price,
        ).otherwise(F.lit(0.0)),
    )


def add_trend_residual_and_item_lags(
    df: DataFrame,
    trend_window_days: int = config.TREND_WINDOW_DAYS,
    rolling_windows: list[int] = config.RESIDUAL_ROLLING_WINDOWS,
    lag_days: list[int] = config.ITEM_RESIDUAL_LAGS,
) -> DataFrame:
    """Compute causal 28d trend, residual target, rolling residual momentum, and item lags."""
    item_order = Window.partitionBy("store_id", "item_id").orderBy("date")

    df = df.withColumn(
        "trend_forecast_28_days",
        F.avg("sales").over(item_order.rowsBetween(-trend_window_days, -1)),
    ).withColumn(
        "residuals",
        F.col("sales") - F.col("trend_forecast_28_days"),
    )

    for w in rolling_windows:
        df = df.withColumn(
            f"residuals_{w}_days",
            F.avg("residuals").over(item_order.rowsBetween(-w, -1)),
        )

    for lag_d in lag_days:
        df = df.withColumn(
            f"residuals_{lag_d}_days_lag",
            F.lag("residuals", lag_d).over(item_order),
        )

    return df


def add_category_lag_features(
    df: DataFrame,
    lag_days: list[int] = config.CATEGORY_SALES_LAGS,
) -> DataFrame:
    """Compute daily store-category unit lags and drop same-day category_sales to prevent leakage."""
    cat_df = df.groupBy("date", "store_id", "cat_id").agg(
        F.sum("sales").alias("category_sales")
    )
    cat_window = Window.partitionBy("store_id", "cat_id").orderBy("date")

    for lag_d in lag_days:
        cat_df = cat_df.withColumn(
            f"cat_sales_{lag_d}d_lag",
            F.lag("category_sales", lag_d).over(cat_window),
        )

    cat_df = cat_df.drop("category_sales")
    return df.join(cat_df, on=["date", "store_id", "cat_id"], how="left")


def fit_or_apply_categorical_encoders(
    df: DataFrame,
    categorical_cols: list[str] = config.CATEGORICAL_FEATURE_COLS,
    indexer_model: PipelineModel | None = None,
) -> tuple[DataFrame, PipelineModel]:
    """Fit StringIndexer pipeline on Train (or apply an existing model) with handleInvalid='keep'."""
    if indexer_model is None:
        index_cols = [f"{c}_index" for c in categorical_cols]
        indexer = StringIndexer(
            inputCols=categorical_cols,
            outputCols=index_cols,
            handleInvalid="keep",
        )
        pipeline = Pipeline(stages=[indexer])
        indexer_model = pipeline.fit(df)
        logger.info("Fitted StringIndexer on Train for columns: %s", categorical_cols)

    encoded_df = indexer_model.transform(df)
    return encoded_df, indexer_model


def build_features(
    df: DataFrame,
    drop_prelaunch_null_price: bool = True,
    drop_null_residuals: bool = True,
    indexer_model: PipelineModel | None = None,
) -> tuple[DataFrame, PipelineModel]:
    """Run the full feature engineering pipeline on a split DataFrame."""
    if drop_prelaunch_null_price:
        before_cnt = df.count()
        df = df.filter(F.col("sell_price").isNotNull())
        after_cnt = df.count()
        logger.info(
            "Filtered pre-launch NULL sell_price rows: %s -> %s (dropped %s)",
            f"{before_cnt:,}",
            f"{after_cnt:,}",
            f"{before_cnt - after_cnt:,}",
        )

    df = add_calendar_and_event_features(df)
    df = add_price_features(df)
    df = add_trend_residual_and_item_lags(df)
    df = add_category_lag_features(df)
    df, indexer_model = fit_or_apply_categorical_encoders(df, indexer_model=indexer_model)

    if drop_null_residuals:
        before_cnt = df.count()
        df = df.filter(F.col("residuals").isNotNull())
        after_cnt = df.count()
        logger.info(
            "Dropped initial-day NULL residual target rows: %s -> %s (dropped %s)",
            f"{before_cnt:,}",
            f"{after_cnt:,}",
            f"{before_cnt - after_cnt:,}",
        )

    return df, indexer_model


def log_split_summary(df: DataFrame, label: str) -> None:
    """Log row count and date range for a dataset split."""
    stats = df.agg(
        F.count("*").alias("rows"),
        F.min("date").alias("min_date"),
        F.max("date").alias("max_date"),
        F.countDistinct("date").alias("days"),
    ).collect()[0]
    logger.info(
        "%s -> rows=%s | days=%s | range=%s -> %s",
        label,
        f"{stats['rows']:,}",
        stats["days"],
        stats["min_date"],
        stats["max_date"],
    )


def run_feature_pipeline(parquet_path: Path = config.WORKING_PARQUET_PATH) -> None:
    """Split working subset chronologically and build features strictly on Train."""
    spark = create_spark_session(app_name="Bullwhip_M5_FeatureEngineering")
    try:
        logger.info("Step 1/4: Loading working subset from %s...", parquet_path)
        working_df = spark.read.parquet(str(parquet_path))

        logger.info(
            "Step 2/4: Splitting chronologically (val >= %s, test >= %s)...",
            config.VAL_START_DATE,
            config.TEST_START_DATE,
        )
        train_raw, val_raw, test_raw = split_train_val_test(working_df)

        save_parquet(train_raw, config.TRAIN_RAW_PARQUET_PATH, partition_col=config.PARQUET_PARTITION_COL)
        save_parquet(val_raw, config.VAL_RAW_PARQUET_PATH, partition_col=config.PARQUET_PARTITION_COL)
        save_parquet(test_raw, config.TEST_RAW_PARQUET_PATH, partition_col=config.PARQUET_PARTITION_COL)

        train_reloaded = spark.read.parquet(str(config.TRAIN_RAW_PARQUET_PATH))
        val_reloaded = spark.read.parquet(str(config.VAL_RAW_PARQUET_PATH))
        test_reloaded = spark.read.parquet(str(config.TEST_RAW_PARQUET_PATH))

        log_split_summary(train_reloaded, "Train Raw")
        log_split_summary(val_reloaded, "Val Raw  ")
        log_split_summary(test_reloaded, "Test Raw ")

        logger.info("Step 3/4: Building features strictly on Train data...")
        train_features_df, indexer_model = build_features(
            train_reloaded,
            drop_prelaunch_null_price=True,
            drop_null_residuals=True,
            indexer_model=None,
        )

        # Quick sanity log on event_name & event_in_10_days
        event_stats = train_features_df.agg(
            F.countDistinct("event_name").alias("distinct_events"),
            F.sum("is_event").alias("event_rows"),
            F.sum("event_in_10_days").alias("event_in_10d_rows"),
        ).collect()[0]
        logger.info(
            "Event feature check -> distinct event_name=%s | is_event rows=%s | event_in_10_days rows=%s",
            event_stats["distinct_events"],
            f"{event_stats['event_rows']:,}",
            f"{event_stats['event_in_10d_rows']:,}",
        )

        logger.info("Step 4/4: Saving Train features Parquet & Train-fitted StringIndexer...")
        save_parquet(
            train_features_df,
            config.TRAIN_FEATURES_PARQUET_PATH,
            partition_col=config.PARQUET_PARTITION_COL,
        )
        config.STRING_INDEXER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        indexer_model.write().overwrite().save(str(config.STRING_INDEXER_MODEL_PATH))

        final_train = spark.read.parquet(str(config.TRAIN_FEATURES_PARQUET_PATH))
        log_split_summary(final_train, "Train Features (Saved)")
        logger.info("Train features columns (%d): %s", len(final_train.columns), final_train.columns)
        logger.info("Saved StringIndexer model -> %s", config.STRING_INDEXER_MODEL_PATH)
    except Exception:
        logger.exception("Feature engineering pipeline failed.")
        raise
    finally:
        spark.stop()
        logger.info("SparkSession stopped cleanly.")


if __name__ == "__main__":
    run_feature_pipeline()
