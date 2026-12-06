"""Exploratory Data Analysis (EDA) on the Kaggle M5 working subset Parquet dataset.

Mirrors the EDA section of ``EDA.ipynb`` (Part A: #1-#8) and adds M5 + Bullwhip-focused
analyses (Part B: #9-#14) using only columns in ``m5_working_subset.parquet``.

Artifacts produced:
- Summary tables (.csv) in ``outputs/eda_csv/``
- Duplicate (.csv + .xlsx) tables in ``outputs/eda_export/``
- Charts (.png) in ``outputs/eda_plots/``
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.plotting import lag_plot
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

import config
from src.demand_forecasting.data_loader import create_spark_session
from src.logger import get_logger


logger = get_logger("eda")

sns.set_theme(style="whitegrid", palette="deep")


def save_eda_table(pdf: pd.DataFrame, table_name: str) -> None:
    """Save an EDA summary table to eda_csv (.csv) and eda_export (.csv + .xlsx)."""
    config.EDA_CSV_DIR.mkdir(parents=True, exist_ok=True)
    config.EDA_EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    pdf.to_csv(config.EDA_CSV_DIR / f"{table_name}.csv", index=False)
    pdf.to_csv(config.EDA_EXPORT_DIR / f"{table_name}.csv", index=False)
    pdf.to_excel(config.EDA_EXPORT_DIR / f"{table_name}.xlsx", index=False)
    logger.info("Saved table %s (%s rows)", table_name, f"{len(pdf):,}")


def save_plot(fig: plt.Figure, filename: str) -> None:
    """Save a matplotlib figure as a high-DPI PNG in outputs/eda_plots/ and close it."""
    config.EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.EDA_PLOTS_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot %s", filename)


def add_derived_columns(df: DataFrame) -> DataFrame:
    """Add non-destructive derived columns for EDA (revenue, year_month, active SNAP flag)."""
    snap_active = (
        F.when(F.col("state_id") == "CA", F.col("snap_CA"))
        .when(F.col("state_id") == "TX", F.col("snap_TX"))
        .when(F.col("state_id") == "WI", F.col("snap_WI"))
        .otherwise(F.lit(0))
    )
    return (
        df.withColumn("revenue", F.col("sales") * F.coalesce(F.col("sell_price"), F.lit(0.0)))
        .withColumn("year_month", F.date_format("date", "yyyy-MM"))
        .withColumn("snap_active", snap_active)
        .withColumn("event_type_clean", F.coalesce(F.col("event_type_1"), F.lit("No_Event")))
    )


def aggregate_sales_by_cols(df: DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Reusable Spark aggregation for units, revenue, average sales, and revenue share."""
    agg_df = (
        df.groupBy(*group_cols)
        .agg(
            F.sum("sales").alias("total_units"),
            F.round(F.sum("revenue"), 2).alias("total_revenue"),
            F.round(F.avg("sales"), 4).alias("avg_sales_per_row"),
            F.countDistinct("item_id").alias("unique_items"),
        )
        .orderBy(F.desc("total_revenue"))
    )
    pdf = agg_df.toPandas()
    total_rev = pdf["total_revenue"].sum()
    pdf["revenue_share_pct"] = (
        (pdf["total_revenue"] / total_rev * 100).round(2) if total_rev > 0 else 0.0
    )
    return pdf


def eda_01_to_03_hierarchy_and_top_items(df: DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """EDA #1-#3: Sales & revenue by store, category/department, and top 10 items."""
    store_pdf = aggregate_sales_by_cols(df, ["store_id", "state_id"])
    save_eda_table(store_pdf, "eda_01_sales_by_store")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=store_pdf, x="store_id", y="total_revenue", hue="state_id", dodge=False, ax=ax)
    ax.set_title("Total Revenue by Store (Working Subset)")
    ax.set_xlabel("Store ID")
    ax.set_ylabel("Total Revenue ($)")
    save_plot(fig, "01_sales_by_store.png")

    cat_pdf = aggregate_sales_by_cols(df, ["cat_id"])
    dept_pdf = aggregate_sales_by_cols(df, ["cat_id", "dept_id"])
    save_eda_table(cat_pdf, "eda_02a_sales_by_category")
    save_eda_table(dept_pdf, "eda_02b_sales_by_department")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=cat_pdf, x="cat_id", y="total_revenue", ax=axes[0])
    axes[0].set_title("Total Revenue by Category")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Total Revenue ($)")

    sns.barplot(data=dept_pdf, x="dept_id", y="total_revenue", hue="cat_id", dodge=False, ax=axes[1])
    axes[1].set_title("Total Revenue by Department")
    axes[1].set_xlabel("Department")
    axes[1].set_ylabel("Total Revenue ($)")
    axes[1].tick_params(axis="x", rotation=30)
    save_plot(fig, "02_sales_by_category_and_dept.png")

    top10_pdf = aggregate_sales_by_cols(df, ["item_id", "dept_id", "cat_id"]).head(10)
    save_eda_table(top10_pdf, "eda_03_top10_items")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=top10_pdf, y="item_id", x="total_revenue", hue="cat_id", dodge=False, ax=ax)
    ax.set_title("Top 10 Items by Total Revenue")
    ax.set_xlabel("Total Revenue ($)")
    ax.set_ylabel("Item ID")
    save_plot(fig, "03_top10_items.png")

    return store_pdf, cat_pdf


def eda_04_to_05_temporal_trends(df: DataFrame) -> None:
    """EDA #4-#5: Year-over-year monthly sales & monthly trajectory by category."""
    yoy_pdf = (
        df.groupBy("year", "month")
        .agg(
            F.sum("sales").alias("total_units"),
            F.round(F.sum("revenue"), 2).alias("total_revenue"),
        )
        .orderBy("year", "month")
        .toPandas()
    )
    save_eda_table(yoy_pdf, "eda_04_yoy_monthly_sales")

    fig, ax = plt.subplots(figsize=(11, 5))
    for yr, grp in yoy_pdf.groupby("year"):
        ax.plot(grp["month"], grp["total_units"], marker="o", label=str(yr))
    ax.set_title("Year-over-Year Monthly Unit Sales (2011–2016)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Units Sold")
    ax.set_xticks(range(1, 13))
    ax.legend(title="Year")
    save_plot(fig, "04_yoy_monthly_sales.png")

    cat_monthly_pdf = (
        df.groupBy("year_month", "cat_id")
        .agg(
            F.sum("sales").alias("total_units"),
            F.round(F.sum("revenue"), 2).alias("total_revenue"),
        )
        .orderBy("year_month", "cat_id")
        .toPandas()
    )
    save_eda_table(cat_monthly_pdf, "eda_05_monthly_sales_by_category")

    fig, ax = plt.subplots(figsize=(13, 5))
    for cat, grp in cat_monthly_pdf.groupby("cat_id"):
        ax.plot(grp["year_month"], grp["total_units"], label=cat)
    ax.set_title("Monthly Unit Sales Over Time by Category")
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Total Units Sold")
    tick_idx = np.linspace(0, len(cat_monthly_pdf["year_month"].unique()) - 1, 12, dtype=int)
    months_sorted = sorted(cat_monthly_pdf["year_month"].unique())
    ax.set_xticks([months_sorted[i] for i in tick_idx])
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Category")
    save_plot(fig, "05_monthly_sales_by_category.png")


def eda_06_to_08_top_store_and_time_series(
    df: DataFrame,
    store_pdf: pd.DataFrame,
    cat_pdf: pd.DataFrame,
) -> None:
    """EDA #6-#8: Top store breakdown, seasonal decomposition, ACF/PACF, and lag-1 plot."""
    top_store = store_pdf.iloc[0]["store_id"]
    top_cat = cat_pdf.iloc[0]["cat_id"]
    logger.info("Top-revenue store: %s | Top-revenue category: %s", top_store, top_cat)

    top_store_df = df.filter(F.col("store_id") == top_store)
    store_depts_pdf = aggregate_sales_by_cols(top_store_df, ["dept_id", "cat_id"])
    store_top10_pdf = aggregate_sales_by_cols(top_store_df, ["item_id", "dept_id"]).head(10)

    save_eda_table(store_depts_pdf, "eda_06a_top_store_depts")
    save_eda_table(store_top10_pdf, "eda_06b_top_store_top10_items")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=store_depts_pdf, x="dept_id", y="total_revenue", ax=axes[0])
    axes[0].set_title(f"{top_store} — Revenue by Department")
    axes[0].tick_params(axis="x", rotation=30)

    sns.barplot(data=store_top10_pdf, y="item_id", x="total_revenue", ax=axes[1])
    axes[1].set_title(f"{top_store} — Top 10 Items by Revenue")
    save_plot(fig, "06_top_store_deep_dive.png")

    top_item = store_top10_pdf.iloc[0]["item_id"]
    logger.info("Running seasonal decomposition & ACF/PACF on %s @ %s", top_item, top_store)

    item_ts_pdf = (
        top_store_df.filter(F.col("item_id") == top_item)
        .select("date", "sales")
        .orderBy("date")
        .toPandas()
    )
    item_ts_pdf["date"] = pd.to_datetime(item_ts_pdf["date"])
    item_ts_pdf = item_ts_pdf.set_index("date").asfreq("D")

    # Zoom last N days so weekly seasonal wave is crisp and readable
    recent_series = item_ts_pdf["sales"].tail(config.SEASONAL_DECOMPOSE_WINDOW_DAYS)
    decomp = seasonal_decompose(recent_series, model="additive", period=config.SEASONAL_DECOMPOSE_PERIOD)

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    decomp.observed.plot(
        ax=axes[0],
        title=f"Seasonal Decomposition (period={config.SEASONAL_DECOMPOSE_PERIOD}, Last {config.SEASONAL_DECOMPOSE_WINDOW_DAYS}d) — {top_item} @ {top_store}",
    )
    axes[0].set_ylabel("Observed")
    decomp.trend.plot(ax=axes[1])
    axes[1].set_ylabel("Trend")
    decomp.seasonal.plot(ax=axes[2])
    axes[2].set_ylabel("Seasonal")
    decomp.resid.plot(ax=axes[3])
    axes[3].set_ylabel("Residual")
    save_plot(fig, "07_seasonal_decomposition_top_item.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    plot_acf(item_ts_pdf["sales"], lags=config.ACF_PACF_LAGS, ax=axes[0])
    axes[0].set_title(f"ACF ({config.ACF_PACF_LAGS} Lags) — {top_item} @ {top_store}")
    plot_pacf(item_ts_pdf["sales"], lags=config.ACF_PACF_LAGS, ax=axes[1], method="ywm")
    axes[1].set_title(f"PACF ({config.ACF_PACF_LAGS} Lags) — {top_item} @ {top_store}")
    save_plot(fig, "08a_acf_pacf_top_item.png")

    cat_ts_pdf = (
        top_store_df.filter(F.col("cat_id") == top_cat)
        .groupBy("date")
        .agg(F.sum("sales").alias("sales"))
        .orderBy("date")
        .toPandas()
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    plot_acf(cat_ts_pdf["sales"], lags=config.ACF_PACF_LAGS, ax=axes[0])
    axes[0].set_title(f"ACF ({config.ACF_PACF_LAGS} Lags) — {top_cat} @ {top_store}")
    plot_pacf(cat_ts_pdf["sales"], lags=config.ACF_PACF_LAGS, ax=axes[1], method="ywm")
    axes[1].set_title(f"PACF ({config.ACF_PACF_LAGS} Lags) — {top_cat} @ {top_store}")
    save_plot(fig, "08b_acf_pacf_top_category.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    lag_plot(item_ts_pdf["sales"], lag=1, ax=axes[0], alpha=0.4)
    axes[0].set_title(f"Lag-1 Scatter — {top_item} @ {top_store}")
    lag_plot(cat_ts_pdf["sales"], lag=1, ax=axes[1], alpha=0.4)
    axes[1].set_title(f"Lag-1 Scatter — {top_cat} @ {top_store}")
    save_plot(fig, "08c_lag1_scatter.png")


def eda_09_to_10_calendar_events_and_snap(df: DataFrame) -> None:
    """EDA #9-#10: Day-of-week pattern, Event-type lift, and SNAP benefit lift."""
    weekday_pdf = (
        df.groupBy("wday", "weekday", "cat_id")
        .agg(
            F.round(F.avg("sales"), 4).alias("avg_sales"),
            F.sum("sales").alias("total_units"),
        )
        .orderBy("wday", "cat_id")
        .toPandas()
    )
    save_eda_table(weekday_pdf, "eda_09_weekday_pattern")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=weekday_pdf, x="weekday", y="avg_sales", hue="cat_id", marker="o", ax=ax)
    ax.set_title("Average Sales per Store-Day by Day of Week (US Calendar Intact)")
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Avg Units / Store-Day")
    save_plot(fig, "09_weekday_pattern.png")

    event_pdf = (
        df.groupBy("event_type_clean", "cat_id")
        .agg(
            F.round(F.avg("sales"), 4).alias("avg_sales"),
            F.count("*").alias("row_count"),
        )
        .orderBy("cat_id", "event_type_clean")
        .toPandas()
    )
    save_eda_table(event_pdf, "eda_10a_event_lift")

    snap_pdf = (
        df.groupBy("snap_active", "cat_id")
        .agg(
            F.round(F.avg("sales"), 4).alias("avg_sales"),
            F.count("*").alias("row_count"),
        )
        .orderBy("cat_id", "snap_active")
        .toPandas()
    )
    snap_pdf["snap_label"] = snap_pdf["snap_active"].map({0: "Non-SNAP Day", 1: "SNAP Day"})
    save_eda_table(snap_pdf, "eda_10b_snap_lift")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=event_pdf, x="event_type_clean", y="avg_sales", hue="cat_id", ax=axes[0])
    axes[0].set_title("Average Sales by Event Type vs. Normal Days")
    axes[0].set_xlabel("Event Type")
    axes[0].set_ylabel("Avg Units / Store-Day")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(data=snap_pdf, x="cat_id", y="avg_sales", hue="snap_label", ax=axes[1])
    axes[1].set_title("SNAP Benefit Day vs. Non-SNAP Day Sales Lift")
    axes[1].set_xlabel("Category")
    axes[1].set_ylabel("Avg Units / Store-Day")
    save_plot(fig, "10_event_and_snap_lift.png")


def eda_11_bullwhip_demand_intermittency(df: DataFrame) -> None:
    """EDA #11: Syntetos-Boylan ADI vs. CV² demand classification for Bullwhip risk."""
    article_daily = df.groupBy("dept_id", "cat_id", "item_id", "date").agg(
        F.sum("sales").alias("daily_sales")
    )

    intermittency_df = (
        article_daily.groupBy("dept_id", "cat_id", "item_id")
        .agg(
            F.count("*").alias("total_days"),
            F.sum(F.when(F.col("daily_sales") > 0, 1).otherwise(0)).alias("nonzero_days"),
            F.avg(F.when(F.col("daily_sales") > 0, F.col("daily_sales"))).alias("mean_nonzero"),
            F.stddev(F.when(F.col("daily_sales") > 0, F.col("daily_sales"))).alias("std_nonzero"),
            F.sum("daily_sales").alias("total_units"),
        )
        .withColumn("adi", F.round(F.col("total_days") / F.col("nonzero_days"), 4))
        .withColumn(
            "cv2",
            F.round(F.pow(F.col("std_nonzero") / F.col("mean_nonzero"), 2), 4),
        )
        .withColumn(
            "demand_class",
            F.when((F.col("adi") < config.ADI_THRESHOLD) & (F.col("cv2") < config.CV2_THRESHOLD), "Smooth")
            .when((F.col("adi") < config.ADI_THRESHOLD) & (F.col("cv2") >= config.CV2_THRESHOLD), "Erratic")
            .when((F.col("adi") >= config.ADI_THRESHOLD) & (F.col("cv2") < config.CV2_THRESHOLD), "Intermittent")
            .otherwise("Lumpy"),
        )
        .orderBy(F.desc("cv2"))
    )
    pdf = intermittency_df.toPandas()
    save_eda_table(pdf, "eda_11_bullwhip_demand_intermittency")

    class_counts = pdf["demand_class"].value_counts().to_dict()
    logger.info("Syntetos-Boylan SKU Demand Classes (140 items): %s", class_counts)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=pdf, x="adi", y="cv2", hue="cat_id", style="demand_class", s=70, ax=ax)
    ax.axvline(config.ADI_THRESHOLD, color="red", linestyle="--", linewidth=1.2, label=f"ADI = {config.ADI_THRESHOLD}")
    ax.axhline(config.CV2_THRESHOLD, color="blue", linestyle="--", linewidth=1.2, label=f"CV² = {config.CV2_THRESHOLD}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Bullwhip Risk Matrix — SKU Demand Intermittency (ADI vs. CV²)")
    ax.set_xlabel("Average Demand Interval — ADI (log scale)")
    ax.set_ylabel("Squared Coefficient of Variation — CV² (log scale)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(fig, "11_bullwhip_adi_cv2_matrix.png")


def eda_12_prelaunch_null_price_check(df: DataFrame) -> None:
    """EDA #12: Verify whether sell_price IS NULL rows correspond strictly to pre-launch zero sales."""
    overall_pdf = (
        df.withColumn("price_status", F.when(F.col("sell_price").isNull(), "NULL_PreLaunch").otherwise("Active_Priced"))
        .groupBy("dept_id", "price_status")
        .agg(
            F.count("*").alias("row_count"),
            F.sum("sales").alias("total_sales"),
            F.sum(F.when(F.col("sales") > 0, 1).otherwise(0)).alias("nonzero_sales_rows"),
        )
        .orderBy("dept_id", "price_status")
        .toPandas()
    )
    save_eda_table(overall_pdf, "eda_12_prelaunch_null_price_check")

    null_rows = overall_pdf[overall_pdf["price_status"] == "NULL_PreLaunch"]
    logger.info(
        "Pre-launch NULL price check -> total_rows=%s, nonzero_sales_rows=%s, total_sales=%s",
        f"{int(null_rows['row_count'].sum()):,}",
        f"{int(null_rows['nonzero_sales_rows'].sum()):,}",
        f"{int(null_rows['total_sales'].sum()):,}",
    )

    pivot_pdf = overall_pdf.pivot(index="dept_id", columns="price_status", values="row_count").fillna(0)
    pct_pdf = pivot_pdf.div(pivot_pdf.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    pct_pdf[["Active_Priced", "NULL_PreLaunch"]].plot(kind="bar", stacked=True, ax=ax, color=["#2b8cbe", "#f03b20"])
    ax.set_title("Active Priced vs. Pre-Launch (NULL Price) Row Share by Department")
    ax.set_xlabel("Department")
    ax.set_ylabel("Share of Rows (%)")
    ax.tick_params(axis="x", rotation=30)
    save_plot(fig, "12_prelaunch_null_price_share.png")


def eda_13_price_volatility_vs_demand(df: DataFrame) -> None:
    """EDA #13: Inspect price-change correlation with sales and demand lift on price drops."""
    active_df = df.filter(F.col("sell_price").isNotNull())

    item_price_window = Window.partitionBy("store_id", "item_id").orderBy("date")
    price_changes = (
        active_df.withColumn("prev_price", F.lag("sell_price", 1).over(item_price_window))
        .withColumn(
            "price_move",
            F.when(F.col("prev_price").isNull(), "Initial")
            .when(F.col("sell_price") < F.col("prev_price"), "Price_Drop")
            .when(F.col("sell_price") > F.col("prev_price"), "Price_Increase")
            .otherwise("No_Change"),
        )
    )

    move_pdf = (
        price_changes.filter(F.col("price_move") != "Initial")
        .groupBy("cat_id", "price_move")
        .agg(
            F.count("*").alias("observations"),
            F.round(F.avg("sales"), 4).alias("avg_sales"),
        )
        .orderBy("cat_id", "price_move")
        .toPandas()
    )
    save_eda_table(move_pdf, "eda_13a_price_move_demand_lift")

    corr_pdf = (
        active_df.groupBy("dept_id", "cat_id", "item_id")
        .agg(
            F.round(F.min("sell_price"), 4).alias("min_price"),
            F.round(F.max("sell_price"), 4).alias("max_price"),
            F.round(F.corr("sell_price", "sales"), 4).alias("price_sales_corr"),
            F.countDistinct("sell_price").alias("distinct_prices"),
        )
        .withColumn(
            "price_fluctuation_pct",
            F.round(((F.col("max_price") - F.col("min_price")) / F.col("min_price")) * 100, 2),
        )
        .orderBy(F.desc("price_fluctuation_pct"))
        .toPandas()
    )
    save_eda_table(corr_pdf, "eda_13b_item_price_sales_correlation")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=move_pdf, x="cat_id", y="avg_sales", hue="price_move", ax=axes[0])
    axes[0].set_title("Average Sales on Price Drop vs. No Change vs. Increase")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Avg Units / Store-Day")

    valid_corr = corr_pdf["price_sales_corr"].dropna()
    sns.histplot(valid_corr, bins=25, kde=True, ax=axes[1])
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_title("Distribution of Item-Level Price vs. Sales Correlation")
    axes[1].set_xlabel("Pearson Correlation (sell_price vs. sales)")
    save_plot(fig, "13_price_drop_demand_lift.png")


def eda_14_state_and_quartile_summary(df: DataFrame) -> None:
    """EDA #14: Regional state breakdown and validation of 4-quartile stratified subset."""
    state_pdf = aggregate_sales_by_cols(df, ["state_id"])
    save_eda_table(state_pdf, "eda_14a_sales_by_state")

    item_totals = df.groupBy("dept_id", "item_id").agg(
        F.sum("sales").alias("total_units"),
        F.round(F.sum("revenue"), 2).alias("total_revenue"),
        F.round(F.avg("sales"), 4).alias("avg_sales"),
        F.round(F.stddev("sales"), 4).alias("std_sales"),
    )
    q_win = Window.partitionBy("dept_id").orderBy(F.col("total_units").asc(), F.col("item_id").asc())
    quartile_pdf = (
        item_totals.withColumn("volume_quartile", F.ntile(config.NUM_VOLUME_QUARTILES).over(q_win))
        .groupBy("volume_quartile")
        .agg(
            F.count("*").alias("item_count"),
            F.sum("total_units").alias("total_units"),
            F.round(F.sum("total_revenue"), 2).alias("total_revenue"),
            F.round(F.avg("avg_sales"), 4).alias("mean_item_avg_sales"),
            F.round(F.avg("std_sales"), 4).alias("mean_item_std_sales"),
        )
        .orderBy("volume_quartile")
        .toPandas()
    )
    save_eda_table(quartile_pdf, "eda_14b_quartile_summary")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=state_pdf, x="state_id", y="total_revenue", ax=axes[0])
    axes[0].set_title("Total Revenue by State (CA, TX, WI)")
    axes[0].set_xlabel("State")
    axes[0].set_ylabel("Total Revenue ($)")

    sns.barplot(data=quartile_pdf, x="volume_quartile", y="total_units", ax=axes[1])
    axes[1].set_title("Total Unit Sales Across Volume Quartiles (Q1 Slow → Q4 Fast)")
    axes[1].set_xlabel("Volume Quartile")
    axes[1].set_ylabel("Total Units Sold")
    save_plot(fig, "14_state_and_quartile_summary.png")


def run_eda(parquet_path: Path = config.WORKING_PARQUET_PATH) -> None:
    """Run all 14 EDA analyses on the working subset Parquet and export tables + PNG plots."""
    spark = create_spark_session(app_name="Bullwhip_M5_EDA")
    try:
        logger.info("Loading working subset from %s...", parquet_path)
        raw_df = spark.read.parquet(str(parquet_path))
        df = add_derived_columns(raw_df).cache()
        row_count = df.count()
        logger.info("Cached %s rows for EDA.", f"{row_count:,}")

        store_pdf, cat_pdf = eda_01_to_03_hierarchy_and_top_items(df)
        eda_04_to_05_temporal_trends(df)
        eda_06_to_08_top_store_and_time_series(df, store_pdf, cat_pdf)
        eda_09_to_10_calendar_events_and_snap(df)
        eda_11_bullwhip_demand_intermittency(df)
        eda_12_prelaunch_null_price_check(df)
        eda_13_price_volatility_vs_demand(df)
        eda_14_state_and_quartile_summary(df)

        logger.info("All 14 EDA analyses completed successfully!")
    except Exception:
        logger.exception("EDA pipeline failed.")
        raise
    finally:
        spark.stop()
        logger.info("SparkSession stopped cleanly.")


if __name__ == "__main__":
    run_eda()
