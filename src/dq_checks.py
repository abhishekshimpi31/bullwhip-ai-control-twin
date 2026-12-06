"""Data Quality (DQ) checks on the Kaggle M5 working subset Parquet dataset.

Runs four DQ checks without modifying the underlying data:
1. Missing dates per article (and store-day completeness).
2. Null and blank value counts per column.
3. Per-article sales statistics (zero-sales days, min, max, avg) & price fluctuations.
4. Column data type & value-domain validation.

Exports every result table as:
- ``outputs/eda_csv/<table_name>.csv``
- ``outputs/eda_export/<table_name>.csv``
- ``outputs/eda_export/<table_name>.xlsx``
"""

from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from data_loader import PROJECT_ROOT, WORKING_PARQUET_PATH, create_spark_session
from logger import get_logger


logger = get_logger("dq_checks")


EDA_CSV_DIR = PROJECT_ROOT / "outputs" / "eda_csv"
EDA_EXPORT_DIR = PROJECT_ROOT / "outputs" / "eda_export"

EXPECTED_DTYPES: dict[str, str] = {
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


def save_dq_table(pdf: pd.DataFrame, table_name: str) -> None:
    """Save a pandas DataFrame to eda_csv (.csv) and eda_export (.csv + .xlsx)."""
    EDA_CSV_DIR.mkdir(parents=True, exist_ok=True)
    EDA_EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_primary = EDA_CSV_DIR / f"{table_name}.csv"
    csv_export = EDA_EXPORT_DIR / f"{table_name}.csv"
    xlsx_export = EDA_EXPORT_DIR / f"{table_name}.xlsx"

    pdf.to_csv(csv_primary, index=False)
    pdf.to_csv(csv_export, index=False)
    pdf.to_excel(xlsx_export, index=False)
    logger.info(
        "Saved %s: %s rows -> eda_csv (.csv) & eda_export (.csv, .xlsx)",
        table_name,
        f"{len(pdf):,}",
    )


def check_missing_dates_per_article(df: DataFrame) -> pd.DataFrame:
    """DQ Check 1: Verify date continuity and store-day completeness per article."""
    article_dates = (
        df.groupBy("dept_id", "cat_id", "item_id")
        .agg(
            F.min("date").alias("min_date"),
            F.max("date").alias("max_date"),
            F.countDistinct("date").alias("distinct_dates"),
            F.countDistinct("store_id").alias("stores_present"),
            F.count("*").alias("total_rows"),
        )
        .withColumn("expected_dates", F.datediff("max_date", "min_date") + F.lit(1))
        .withColumn("missing_dates_count", F.col("expected_dates") - F.col("distinct_dates"))
        .withColumn("expected_store_day_rows", F.col("stores_present") * F.col("expected_dates"))
        .withColumn(
            "missing_store_day_rows",
            F.col("expected_store_day_rows") - F.col("total_rows"),
        )
        .withColumn(
            "has_missing_dates",
            (F.col("missing_dates_count") > 0) | (F.col("missing_store_day_rows") > 0),
        )
        .orderBy("dept_id", "item_id")
    )
    return article_dates.toPandas()


def check_null_and_blank_columns(df: DataFrame) -> pd.DataFrame:
    """DQ Check 2: Count NULL and blank string values across every column."""
    total_rows = df.count()
    agg_exprs = []

    for field in df.schema.fields:
        col_name = field.name
        agg_exprs.append(
            F.sum(F.when(F.col(col_name).isNull(), 1).otherwise(0)).alias(f"{col_name}__null")
        )
        if isinstance(field.dataType, T.StringType):
            agg_exprs.append(
                F.sum(
                    F.when(
                        F.col(col_name).isNotNull() & (F.trim(F.col(col_name)) == ""), 1
                    ).otherwise(0)
                ).alias(f"{col_name}__blank")
            )
        else:
            agg_exprs.append(F.lit(0).alias(f"{col_name}__blank"))

    counts_row = df.agg(*agg_exprs).collect()[0].asDict()

    records = []
    for field in df.schema.fields:
        col_name = field.name
        null_cnt = int(counts_row[f"{col_name}__null"])
        blank_cnt = int(counts_row[f"{col_name}__blank"])
        combined_cnt = null_cnt + blank_cnt
        records.append(
            {
                "column_name": col_name,
                "data_type": field.dataType.simpleString(),
                "total_rows": total_rows,
                "null_count": null_cnt,
                "null_pct": round((null_cnt / total_rows) * 100, 4) if total_rows else 0.0,
                "blank_count": blank_cnt,
                "blank_pct": round((blank_cnt / total_rows) * 100, 4) if total_rows else 0.0,
                "null_or_blank_count": combined_cnt,
                "null_or_blank_pct": (
                    round((combined_cnt / total_rows) * 100, 4) if total_rows else 0.0
                ),
                "has_null_or_blank": combined_cnt > 0,
            }
        )

    return pd.DataFrame(records).sort_values(
        by=["null_or_blank_count", "column_name"], ascending=[False, True]
    )


def check_article_sales_and_prices(df: DataFrame) -> pd.DataFrame:
    """DQ Check 3: Per-article zero-sales days, min/max/avg sales, and price fluctuations."""
    store_day_stats = df.groupBy("dept_id", "cat_id", "item_id").agg(
        F.count("*").alias("total_store_days"),
        F.sum(F.when(F.col("sales") == 0, 1).otherwise(0)).alias("zero_sales_store_days"),
        F.sum("sales").alias("total_sales"),
        F.min("sales").alias("min_sales"),
        F.max("sales").alias("max_sales"),
        F.round(F.avg("sales"), 4).alias("avg_sales"),
        F.round(F.stddev("sales"), 4).alias("std_sales"),
        F.sum(F.when(F.col("sell_price").isNull(), 1).otherwise(0)).alias("null_price_store_days"),
        F.round(F.min("sell_price"), 4).alias("min_price"),
        F.round(F.max("sell_price"), 4).alias("max_price"),
        F.round(F.avg("sell_price"), 4).alias("avg_price"),
        F.round(F.stddev("sell_price"), 4).alias("std_price"),
        F.countDistinct("sell_price").alias("distinct_price_points"),
    )

    daily_article_zero = (
        df.groupBy("item_id", "date")
        .agg(F.sum("sales").alias("daily_total_sales"))
        .groupBy("item_id")
        .agg(
            F.sum(F.when(F.col("daily_total_sales") == 0, 1).otherwise(0)).alias(
                "zero_sales_calendar_days"
            )
        )
    )

    combined = (
        store_day_stats.join(daily_article_zero, on="item_id", how="left")
        .withColumn(
            "zero_sales_store_days_pct",
            F.round((F.col("zero_sales_store_days") / F.col("total_store_days")) * 100, 2),
        )
        .withColumn("price_range", F.round(F.col("max_price") - F.col("min_price"), 4))
        .withColumn(
            "price_fluctuation_pct",
            F.when(
                F.col("min_price") > 0,
                F.round(((F.col("max_price") - F.col("min_price")) / F.col("min_price")) * 100, 2),
            ).otherwise(F.lit(None)),
        )
        .select(
            "dept_id",
            "cat_id",
            "item_id",
            "total_store_days",
            "zero_sales_store_days",
            "zero_sales_store_days_pct",
            "zero_sales_calendar_days",
            "total_sales",
            "min_sales",
            "max_sales",
            "avg_sales",
            "std_sales",
            "null_price_store_days",
            "min_price",
            "max_price",
            "avg_price",
            "std_price",
            "price_range",
            "price_fluctuation_pct",
            "distinct_price_points",
        )
        .orderBy("dept_id", "item_id")
    )
    return combined.toPandas()


def check_datatypes_and_domains(df: DataFrame) -> pd.DataFrame:
    """DQ Check 4: Validate actual column data types and domain constraints."""
    domain_checks = {
        "sales": (F.col("sales") < 0, "Negative sales values"),
        "sell_price": (
            F.col("sell_price").isNotNull() & (F.col("sell_price") <= 0),
            "Non-positive sell_price values",
        ),
        "wday": (~F.col("wday").between(1, 7), "wday outside 1..7"),
        "month": (~F.col("month").between(1, 12), "month outside 1..12"),
        "snap_CA": (~F.col("snap_CA").isin(0, 1), "snap_CA outside {0, 1}"),
        "snap_TX": (~F.col("snap_TX").isin(0, 1), "snap_TX outside {0, 1}"),
        "snap_WI": (~F.col("snap_WI").isin(0, 1), "snap_WI outside {0, 1}"),
        "d": (~F.col("d").rlike(r"^d_\d+$"), "Malformed day identifier (expected d_<int>)"),
    }

    domain_exprs = [
        F.sum(F.when(cond, 1).otherwise(0)).alias(col_name)
        for col_name, (cond, _) in domain_checks.items()
        if col_name in df.columns
    ]
    domain_counts = df.agg(*domain_exprs).collect()[0].asDict() if domain_exprs else {}

    records = []
    for col_name, actual_dtype in df.dtypes:
        expected_dtype = EXPECTED_DTYPES.get(col_name, "unknown")
        dtype_match = actual_dtype == expected_dtype
        invalid_cnt = int(domain_counts.get(col_name, 0))
        issues = []
        if not dtype_match:
            issues.append(f"Expected {expected_dtype}, got {actual_dtype}")
        if invalid_cnt > 0:
            issues.append(f"{invalid_cnt:,} rows failed check: {domain_checks[col_name][1]}")

        records.append(
            {
                "column_name": col_name,
                "actual_dtype": actual_dtype,
                "expected_dtype": expected_dtype,
                "dtype_match": dtype_match,
                "invalid_value_count": invalid_cnt,
                "has_issue": (not dtype_match) or (invalid_cnt > 0),
                "issue_summary": "; ".join(issues) if issues else "OK",
            }
        )

    return pd.DataFrame(records)


def run_dq_checks(parquet_path: Path = WORKING_PARQUET_PATH) -> None:
    """Run all 4 DQ checks on the working subset Parquet and export CSV + Excel tables."""
    spark = create_spark_session(app_name="Bullwhip_M5_DQChecks")
    try:
        logger.info("Loading working subset from %s...", parquet_path)
        df = spark.read.parquet(str(parquet_path)).cache()
        total_rows = df.count()
        logger.info("Loaded %s rows across %d columns.", f"{total_rows:,}", len(df.columns))

        dq1_pdf = check_missing_dates_per_article(df)
        save_dq_table(dq1_pdf, "dq_1_missing_dates_per_article")

        dq2_pdf = check_null_and_blank_columns(df)
        save_dq_table(dq2_pdf, "dq_2_null_and_blank_columns")

        dq3_pdf = check_article_sales_and_prices(df)
        save_dq_table(dq3_pdf, "dq_3_article_sales_price_stats")

        dq4_pdf = check_datatypes_and_domains(df)
        save_dq_table(dq4_pdf, "dq_4_datatype_and_domain_check")

        logger.info("=== DQ Quick Highlights ===")
        logger.info(
            "1. Articles with missing dates       : %d / %d",
            int(dq1_pdf["has_missing_dates"].sum()),
            len(dq1_pdf),
        )
        logger.info(
            "2. Columns with NULL or blank values : %d / %d",
            int(dq2_pdf["has_null_or_blank"].sum()),
            len(dq2_pdf),
        )
        logger.info(
            "   -> Affected columns: %s",
            dq2_pdf.loc[dq2_pdf["has_null_or_blank"], "column_name"].tolist(),
        )
        logger.info(
            "3. Article sales avg range           : %.4f to %.4f units/store-day",
            dq3_pdf["avg_sales"].min(),
            dq3_pdf["avg_sales"].max(),
        )
        logger.info(
            "   Article price fluctuation range   : %.2f%% to %.2f%%",
            dq3_pdf["price_fluctuation_pct"].min(),
            dq3_pdf["price_fluctuation_pct"].max(),
        )
        logger.info(
            "4. Columns with dtype/domain issues  : %d / %d",
            int(dq4_pdf["has_issue"].sum()),
            len(dq4_pdf),
        )
    except Exception:
        logger.exception("DQ checks failed.")
        raise
    finally:
        spark.stop()
        logger.info("SparkSession stopped cleanly.")


if __name__ == "__main__":
    run_dq_checks()
