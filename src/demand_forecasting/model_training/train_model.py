"""Demand Forecasting Model Training — Full vs. Lean XGBoost on Trend Residuals.

Workflow:
1. Build leakage-free ``val_features.parquet`` and ``test_features.parquet`` in PySpark
   using historical tail context + the saved Train-fitted ``StringIndexer`` model.
2. Stop Spark to free JVM memory, then load compact ``float32`` feature matrices via PyArrow.
3. Train two CUDA-accelerated XGBoost models (mirroring ``Model Training.ipynb``):
   - Model V1: Full Feature Baseline (30 features)
   - Model V2: Lean Pruned Feature Model (21 features)
4. Reconstruct daily demand forecasts ``max(0, trend_forecast_28_days + pred_residuals)``,
   compare against the naive 28-day trend baseline on Validation & Test (WMAPE, RMSE, MAE),
   save the best model + prediction Parquet files, and export evaluation tables & plots.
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
import xgboost as xgb
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

import config
from src.demand_forecasting.data_loader import create_spark_session, save_parquet
from src.demand_forecasting.eda.eda import save_eda_table, save_plot
from src.demand_forecasting.feature_engineering.features import build_features
from src.logger import get_logger


logger = get_logger("train_model")

META_COLS = ["date", "store_id", "item_id", "cat_id", "dept_id", "sales", "trend_forecast_28_days"]


def build_val_and_test_features() -> None:
    """Build leakage-free val and test feature Parquets using Train-fitted StringIndexer."""
    spark = create_spark_session(app_name="Bullwhip_M5_ValTestFeatures")
    try:
        logger.info("Loading saved Train-fitted StringIndexer from %s...", config.STRING_INDEXER_MODEL_PATH)
        indexer_model = PipelineModel.load(str(config.STRING_INDEXER_MODEL_PATH))

        train_tail = spark.read.parquet(str(config.TRAIN_RAW_PARQUET_PATH)).filter(
            F.col("date") >= F.lit(config.HISTORY_CONTEXT_START_DATE)
        )
        val_raw = spark.read.parquet(str(config.VAL_RAW_PARQUET_PATH))
        test_raw = spark.read.parquet(str(config.TEST_RAW_PARQUET_PATH))

        logger.info("Building leakage-free Validation features (context + val_raw)...")
        val_combined = train_tail.unionByName(val_raw)
        val_feat_all, _ = build_features(
            val_combined,
            drop_prelaunch_null_price=True,
            drop_null_residuals=False,
            indexer_model=indexer_model,
        )
        val_features = val_feat_all.filter(F.col("date") >= F.lit(config.VAL_START_DATE))
        save_parquet(val_features, config.VAL_FEATURES_PARQUET_PATH, partition_col=config.PARQUET_PARTITION_COL)
        logger.info("Saved Validation features -> %s (%s rows)", config.VAL_FEATURES_PARQUET_PATH, f"{val_features.count():,}")

        logger.info("Building leakage-free Test features (context + val_raw + test_raw)...")
        test_combined = train_tail.unionByName(val_raw).unionByName(test_raw)
        test_feat_all, _ = build_features(
            test_combined,
            drop_prelaunch_null_price=True,
            drop_null_residuals=False,
            indexer_model=indexer_model,
        )
        test_features = test_feat_all.filter(F.col("date") >= F.lit(config.TEST_START_DATE))
        save_parquet(test_features, config.TEST_FEATURES_PARQUET_PATH, partition_col=config.PARQUET_PARTITION_COL)
        logger.info("Saved Test features -> %s (%s rows)", config.TEST_FEATURES_PARQUET_PATH, f"{test_features.count():,}")
    finally:
        spark.stop()
        logger.info("SparkSession stopped cleanly to free JVM memory before XGBoost training.")


def load_split_pandas(parquet_path: Path, feature_cols: list[str]) -> pd.DataFrame:
    """Load only needed columns from a Parquet dataset and downcast features to float32."""
    cols_to_read = list(dict.fromkeys(META_COLS + feature_cols + [config.TARGET_COL]))
    pdf = pd.read_parquet(parquet_path, columns=cols_to_read)
    for col_name in feature_cols + [config.TARGET_COL, "trend_forecast_28_days"]:
        pdf[col_name] = pdf[col_name].astype(np.float32)
    pdf["sales"] = pdf["sales"].astype(np.float32)
    pdf["date"] = pd.to_datetime(pdf["date"])
    return pdf


def compute_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    """Compute WMAPE (%), RMSE, and MAE between actual sales and reconstructed forecast."""
    abs_err = np.abs(actual - forecast)
    total_actual = float(np.sum(actual))
    wmape = (float(np.sum(abs_err)) / total_actual * 100.0) if total_actual > 0 else 0.0
    rmse = float(np.sqrt(np.mean((actual - forecast) ** 2)))
    mae = float(np.mean(abs_err))
    return {"wmape_pct": round(wmape, 4), "rmse": round(rmse, 4), "mae": round(mae, 4)}


def train_and_evaluate_xgb(
    model_name: str,
    feature_cols: list[str],
    train_pdf: pd.DataFrame,
    val_pdf: pd.DataFrame,
    test_pdf: pd.DataFrame,
    model_path: Path,
) -> tuple[xgb.XGBRegressor, dict, pd.DataFrame, pd.DataFrame]:
    """Train an XGBRegressor on residuals, reconstruct forecasts, and evaluate on Val & Test."""
    logger.info("Training %s (%d features, %s train rows)...", model_name, len(feature_cols), f"{len(train_pdf):,}")

    X_train = train_pdf[feature_cols]
    y_train = train_pdf[config.TARGET_COL]
    X_val = val_pdf[feature_cols]
    y_val = val_pdf[config.TARGET_COL]
    X_test = test_pdf[feature_cols]

    params = dict(config.XGB_PARAMS)
    model = xgb.XGBRegressor(**params)
    try:
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    except Exception as exc:
        logger.warning("CUDA training unavailable (%s); falling back to CPU hist.", exc)
        params["device"] = "cpu"
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    best_iter = getattr(model, "best_iteration", params["n_estimators"])
    logger.info("%s converged at best_iteration=%s", model_name, best_iter)

    val_pred_res = model.predict(X_val)
    test_pred_res = model.predict(X_test)

    val_forecast = np.clip(val_pdf["trend_forecast_28_days"].to_numpy() + val_pred_res, 0.0, None)
    test_forecast = np.clip(test_pdf["trend_forecast_28_days"].to_numpy() + test_pred_res, 0.0, None)

    val_metrics = compute_metrics(val_pdf["sales"].to_numpy(), val_forecast)
    test_metrics = compute_metrics(test_pdf["sales"].to_numpy(), test_forecast)

    logger.info(
        "%s | Val WMAPE=%.2f%% (RMSE=%.4f, MAE=%.4f) | Test WMAPE=%.2f%% (RMSE=%.4f, MAE=%.4f)",
        model_name,
        val_metrics["wmape_pct"],
        val_metrics["rmse"],
        val_metrics["mae"],
        test_metrics["wmape_pct"],
        test_metrics["rmse"],
        test_metrics["mae"],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    logger.info("Saved %s -> %s", model_name, model_path)

    val_out = val_pdf[META_COLS].copy()
    val_out["predicted_residuals"] = val_pred_res
    val_out["final_forecast"] = val_forecast

    test_out = test_pdf[META_COLS].copy()
    test_out["predicted_residuals"] = test_pred_res
    test_out["final_forecast"] = test_forecast

    summary = {
        "model_name": model_name,
        "num_features": len(feature_cols),
        "best_iteration": int(best_iter),
        "val_wmape_pct": val_metrics["wmape_pct"],
        "val_rmse": val_metrics["rmse"],
        "val_mae": val_metrics["mae"],
        "test_wmape_pct": test_metrics["wmape_pct"],
        "test_rmse": test_metrics["rmse"],
        "test_mae": test_metrics["mae"],
    }
    return model, summary, val_out, test_out


def compute_group_wmape(pred_pdf: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute WMAPE, RMSE, and MAE grouped by category or department."""
    rows = []
    for grp_val, grp in pred_pdf.groupby(group_col):
        xgb_m = compute_metrics(grp["sales"].to_numpy(), grp["final_forecast"].to_numpy())
        trend_m = compute_metrics(grp["sales"].to_numpy(), grp["trend_forecast_28_days"].to_numpy())
        rows.append(
            {
                group_col: grp_val,
                "actual_units": round(float(grp["sales"].sum()), 2),
                "forecast_units": round(float(grp["final_forecast"].sum()), 2),
                "trend_baseline_wmape_pct": trend_m["wmape_pct"],
                "xgb_wmape_pct": xgb_m["wmape_pct"],
                "wmape_improvement_pct_pts": round(trend_m["wmape_pct"] - xgb_m["wmape_pct"], 4),
                "xgb_rmse": xgb_m["rmse"],
                "xgb_mae": xgb_m["mae"],
            }
        )
    return pd.DataFrame(rows).sort_values("xgb_wmape_pct")


def export_model_plots(
    best_model: xgb.XGBRegressor,
    best_model_name: str,
    lean_train_pdf: pd.DataFrame,
    best_test_out: pd.DataFrame,
) -> None:
    """Generate and save Feature Importance, Correlation Heatmap, and Actual vs Forecast plots."""
    # 1. Top 15 Feature Importance (Gain)
    booster = best_model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    imp_pdf = (
        pd.DataFrame(list(gain_scores.items()), columns=["feature", "gain"])
        .sort_values("gain", ascending=False)
    )
    save_eda_table(imp_pdf, "model_feature_importance_gain")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=imp_pdf.head(15), y="feature", x="gain", ax=ax)
    ax.set_title(f"Top 15 Feature Drivers by Gain — {best_model_name}")
    ax.set_xlabel("Average Gain")
    ax.set_ylabel("Feature")
    save_plot(fig, "15_model_feature_importance.png")

    # 2. Lean Feature Correlation Heatmap (sampled 200k rows for speed)
    sample_df = lean_train_pdf[config.LEAN_FEATURE_COLS].sample(
        n=min(200_000, len(lean_train_pdf)), random_state=config.RANDOM_SEED
    )
    corr_matrix = sample_df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Lean Feature Correlation Heatmap (Train Sample)")
    save_plot(fig, "16_lean_feature_correlation_heatmap.png")

    # 3. Daily Actual vs. Forecast vs. 28-Day Trend on 28-Day Test Horizon
    daily_test = (
        best_test_out.groupby("date", as_index=False)[
            ["sales", "final_forecast", "trend_forecast_28_days"]
        ]
        .sum()
        .sort_values("date")
    )
    save_eda_table(daily_test, "model_test_daily_actual_vs_forecast")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily_test["date"], daily_test["sales"], marker="o", linewidth=2, label="Actual Sales")
    ax.plot(daily_test["date"], daily_test["final_forecast"], marker="s", linewidth=2, label=f"XGBoost Forecast ({best_model_name})")
    ax.plot(daily_test["date"], daily_test["trend_forecast_28_days"], linestyle="--", linewidth=1.5, label="Naive 28d Trend Baseline")
    ax.set_title("28-Day Test Horizon — Total Daily Actual vs. XGBoost Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Units (1,400 Series)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    save_plot(fig, "17_actual_vs_forecast_test.png")


def run_training_pipeline() -> None:
    """Execute leakage-free Val/Test feature build, Full & Lean XGBoost training, and evaluation."""
    try:
        logger.info("Step 1/4: Generating leakage-free Val & Test feature Parquets...")
        build_val_and_test_features()

        logger.info("Step 2/4: Loading Train, Val, and Test feature matrices (float32)...")
        train_pdf = load_split_pandas(config.TRAIN_FEATURES_PARQUET_PATH, config.FULL_FEATURE_COLS)
        val_pdf = load_split_pandas(config.VAL_FEATURES_PARQUET_PATH, config.FULL_FEATURE_COLS)
        test_pdf = load_split_pandas(config.TEST_FEATURES_PARQUET_PATH, config.FULL_FEATURE_COLS)

        # Baseline 28-day moving average benchmark
        val_base = compute_metrics(val_pdf["sales"].to_numpy(), val_pdf["trend_forecast_28_days"].to_numpy())
        test_base = compute_metrics(test_pdf["sales"].to_numpy(), test_pdf["trend_forecast_28_days"].to_numpy())
        baseline_summary = {
            "model_name": "Naive_28d_Trend_Baseline",
            "num_features": 1,
            "best_iteration": 0,
            "val_wmape_pct": val_base["wmape_pct"],
            "val_rmse": val_base["rmse"],
            "val_mae": val_base["mae"],
            "test_wmape_pct": test_base["wmape_pct"],
            "test_rmse": test_base["rmse"],
            "test_mae": test_base["mae"],
        }
        logger.info(
            "Naive 28d Trend Baseline | Val WMAPE=%.2f%% | Test WMAPE=%.2f%%",
            val_base["wmape_pct"],
            test_base["wmape_pct"],
        )

        logger.info("Step 3/4: Training Model V1 (Full) and Model V2 (Lean)...")
        full_model, full_summary, full_val_out, full_test_out = train_and_evaluate_xgb(
            "XGB_Full_Baseline",
            config.FULL_FEATURE_COLS,
            train_pdf,
            val_pdf,
            test_pdf,
            config.XGB_FULL_MODEL_PATH,
        )
        lean_model, lean_summary, lean_val_out, lean_test_out = train_and_evaluate_xgb(
            "XGB_Lean_Model",
            config.LEAN_FEATURE_COLS,
            train_pdf,
            val_pdf,
            test_pdf,
            config.XGB_LEAN_MODEL_PATH,
        )

        comparison_pdf = pd.DataFrame([baseline_summary, full_summary, lean_summary])
        save_eda_table(comparison_pdf, "model_comparison_metrics")

        if lean_summary["val_wmape_pct"] <= full_summary["val_wmape_pct"]:
            best_model, best_name, best_val_out, best_test_out = (
                lean_model,
                "XGB_Lean_Model",
                lean_val_out,
                lean_test_out,
            )
        else:
            best_model, best_name, best_val_out, best_test_out = (
                full_model,
                "XGB_Full_Baseline",
                full_val_out,
                full_test_out,
            )

        best_model.save_model(str(config.XGB_BEST_MODEL_PATH))
        logger.info("Selected best model by Val WMAPE: %s -> %s", best_name, config.XGB_BEST_MODEL_PATH)

        logger.info("Step 4/4: Saving predictions, breakdown tables, and evaluation plots...")
        best_val_out.to_parquet(config.VAL_PREDICTIONS_PARQUET_PATH, index=False)
        best_test_out.to_parquet(config.TEST_PREDICTIONS_PARQUET_PATH, index=False)
        logger.info("Saved Val predictions -> %s (%s rows)", config.VAL_PREDICTIONS_PARQUET_PATH, f"{len(best_val_out):,}")
        logger.info("Saved Test predictions -> %s (%s rows)", config.TEST_PREDICTIONS_PARQUET_PATH, f"{len(best_test_out):,}")

        cat_wmape_pdf = compute_group_wmape(best_test_out, "cat_id")
        dept_wmape_pdf = compute_group_wmape(best_test_out, "dept_id")
        save_eda_table(cat_wmape_pdf, "model_test_wmape_by_category")
        save_eda_table(dept_wmape_pdf, "model_test_wmape_by_department")

        export_model_plots(best_model, best_name, train_pdf, best_test_out)
        logger.info("Model training & evaluation pipeline completed successfully!")
    except Exception:
        logger.exception("Model training pipeline failed.")
        raise


if __name__ == "__main__":
    run_training_pipeline()
