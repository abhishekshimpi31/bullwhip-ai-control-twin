"""Data ingestion, merging, and percentile-based stratified sampling for Kaggle M5.

Builds two Parquet datasets from raw CSVs in ``data/rawdata/``:
1. ``data/processed/m5_full_merged.parquet`` — Single source of truth (all rows, unfiltered, partitioned by ``dept_id``).
2. ``data/processed/m5_working_subset.parquet`` — Development working subset (140 items × 10 stores = 1,400 series, partitioned by ``dept_id``).
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

import config
from src.logger import get_logger


logger = get_logger("data_loader")


def create_spark_session(
    app_name: str = "Bullwhip_M5_DataLoader",
    driver_memory: str = config.SPARK_DRIVER_MEMORY,
    shuffle_partitions: int = config.SPARK_SHUFFLE_PARTITIONS,
) -> SparkSession:
    """Create a local PySpark session tuned for 16 GB RAM."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder.appName(app_name)
        .master(config.SPARK_MASTER)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.parquet.compression.codec", config.PARQUET_COMPRESSION)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(config.SPARK_LOG_LEVEL)
    logger.info("Initialized SparkSession '%s' (driver_memory=%s, shuffle_partitions=%s)", app_name, driver_memory, shuffle_partitions)
    return spark


def load_raw_m5_tables(
    spark: SparkSession,
    raw_dir: Path = config.RAW_DATA_DIR,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Load raw Kaggle M5 CSV files (sales_train_evaluation, calendar, sell_prices)."""
    sales_path = str(raw_dir / config.RAW_SALES_FILE.name)
    calendar_path = str(raw_dir / config.RAW_CALENDAR_FILE.name)
    prices_path = str(raw_dir / config.RAW_PRICES_FILE.name)

    sales_df = spark.read.csv(sales_path, header=True)

    calendar_df = (
        spark.read.csv(calendar_path, header=True)
        .withColumn("date", F.to_date("date", "yyyy-MM-dd"))
        .withColumn("wm_yr_wk", F.col("wm_yr_wk").cast(T.IntegerType()))
        .withColumn("wday", F.col("wday").cast(T.IntegerType()))
        .withColumn("month", F.col("month").cast(T.IntegerType()))
        .withColumn("year", F.col("year").cast(T.IntegerType()))
        .withColumn("snap_CA", F.col("snap_CA").cast(T.IntegerType()))
        .withColumn("snap_TX", F.col("snap_TX").cast(T.IntegerType()))
        .withColumn("snap_WI", F.col("snap_WI").cast(T.IntegerType()))
    )

    prices_df = (
        spark.read.csv(prices_path, header=True)
        .withColumn("wm_yr_wk", F.col("wm_yr_wk").cast(T.IntegerType()))
        .withColumn("sell_price", F.col("sell_price").cast(T.DoubleType()))
    )

    return sales_df, calendar_df, prices_df


def unpivot_and_merge_m5(
    sales_df: DataFrame,
    calendar_df: DataFrame,
    prices_df: DataFrame,
) -> DataFrame:
    """Unpivot d_1..d_1941 to long format and left-join calendar and sell_prices without filtering."""
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales_df.columns if c.startswith("d_")]

    sales_long_df = sales_df.unpivot(
        ids=id_cols,
        values=day_cols,
        variableColumnName="d",
        valueColumnName="sales",
    ).withColumn("sales", F.col("sales").cast(T.IntegerType()))

    merged_df = (
        sales_long_df.join(F.broadcast(calendar_df), on="d", how="left")
        .join(prices_df, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    )
    return merged_df


def save_parquet(
    df: DataFrame,
    output_path: Path,
    partition_col: str | None = config.PARQUET_PARTITION_COL,
) -> None:
    """Write a Spark DataFrame to Snappy-compressed Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = df.write.mode("overwrite").option("compression", config.PARQUET_COMPRESSION)
    if partition_col:
        writer = writer.partitionBy(partition_col)
    writer.parquet(str(output_path))


def sample_working_subset(
    full_df: DataFrame,
    items_per_quartile: int = config.ITEMS_PER_QUARTILE,
    num_quartiles: int = config.NUM_VOLUME_QUARTILES,
    seed: int = config.RANDOM_SEED,
) -> tuple[DataFrame, DataFrame]:
    """Select representative items per department using deterministic quartile stratification.

    Within each department, items are ranked by total historical sales volume into
    ``num_quartiles`` equal-frequency quartiles, and ``items_per_quartile`` items are
    deterministically sampled from each quartile. All stores and days for the selected
    items are kept unfiltered.
    """
    item_totals = full_df.groupBy("dept_id", "item_id").agg(
        F.sum("sales").alias("total_sales")
    )

    quartile_window = Window.partitionBy("dept_id").orderBy(
        F.col("total_sales").asc(),
        F.col("item_id").asc(),
    )
    ranked_items = item_totals.withColumn(
        "volume_quartile", F.ntile(num_quartiles).over(quartile_window)
    )

    sample_window = Window.partitionBy("dept_id", "volume_quartile").orderBy(
        F.xxhash64(F.lit(seed), F.col("item_id")),
        F.col("item_id").asc(),
    )
    selected_items = (
        ranked_items.withColumn("sample_rank", F.row_number().over(sample_window))
        .filter(F.col("sample_rank") <= items_per_quartile)
        .select("dept_id", "item_id", "volume_quartile", "total_sales")
    )

    working_df = full_df.join(
        F.broadcast(selected_items.select("item_id")),
        on="item_id",
        how="inner",
    )
    return working_df, selected_items


def print_dataset_summary(df: DataFrame, label: str) -> None:
    """Print row counts, hierarchy cardinalities, date range, and null price count."""
    stats = df.agg(
        F.count("*").alias("rows"),
        F.countDistinct("store_id").alias("stores"),
        F.countDistinct("cat_id").alias("categories"),
        F.countDistinct("dept_id").alias("departments"),
        F.countDistinct("item_id").alias("items"),
        F.min("date").alias("min_date"),
        F.max("date").alias("max_date"),
        F.sum(F.when(F.col("sell_price").isNull(), 1).otherwise(0)).alias("null_prices"),
    ).collect()[0]

    logger.info("=== %s ===", label)
    logger.info("Rows        : %s", f"{stats['rows']:,}")
    logger.info("Stores      : %s", stats["stores"])
    logger.info("Categories  : %s", stats["categories"])
    logger.info("Departments : %s", stats["departments"])
    logger.info("Unique Items: %s", f"{stats['items']:,}")
    logger.info("Date Range  : %s -> %s", stats["min_date"], stats["max_date"])
    logger.info("Null Prices : %s (unfiltered)", f"{stats['null_prices']:,}")


def run_data_pipeline(
    raw_dir: Path = config.RAW_DATA_DIR,
    full_parquet_path: Path = config.FULL_PARQUET_PATH,
    working_parquet_path: Path = config.WORKING_PARQUET_PATH,
    items_per_quartile: int = config.ITEMS_PER_QUARTILE,
    num_quartiles: int = config.NUM_VOLUME_QUARTILES,
    seed: int = config.RANDOM_SEED,
) -> None:
    """Execute full M5 ingestion -> single-source Parquet -> working subset Parquet."""
    spark = create_spark_session()
    try:
        logger.info("Step 1/4: Loading raw Kaggle M5 CSV files from %s...", raw_dir)
        sales_df, calendar_df, prices_df = load_raw_m5_tables(spark, raw_dir)

        logger.info("Step 2/4: Unpivoting & merging full M5 dataset (keeping all rows)...")
        full_merged_df = unpivot_and_merge_m5(sales_df, calendar_df, prices_df)
        save_parquet(full_merged_df, full_parquet_path, partition_col="dept_id")
        logger.info("Saved full Parquet -> %s", full_parquet_path)

        logger.info("Step 3/4: Verifying single-source Parquet & applying quartile sampling...")
        full_reloaded_df = spark.read.parquet(str(full_parquet_path))
        print_dataset_summary(full_reloaded_df, "Single Source of Truth (m5_full_merged.parquet)")

        working_df, selected_items_df = sample_working_subset(
            full_reloaded_df,
            items_per_quartile=items_per_quartile,
            num_quartiles=num_quartiles,
            seed=seed,
        )

        logger.info("Sampled items per department & quartile:")
        (
            selected_items_df.groupBy("dept_id")
            .pivot("volume_quartile", [1, 2, 3, 4])
            .count()
            .orderBy("dept_id")
            .show(truncate=False)
        )

        logger.info("Step 4/4: Saving & verifying working subset Parquet...")
        save_parquet(working_df, working_parquet_path, partition_col="dept_id")
        logger.info("Saved working Parquet -> %s", working_parquet_path)

        working_reloaded_df = spark.read.parquet(str(working_parquet_path))
        print_dataset_summary(working_reloaded_df, "Working Subset (m5_working_subset.parquet)")
    except Exception:
        logger.exception("Data pipeline failed.")
        raise
    finally:
        spark.stop()
        logger.info("SparkSession stopped cleanly.")


if __name__ == "__main__":
    run_data_pipeline()
