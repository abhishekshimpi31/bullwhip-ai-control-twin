"""Polished Phase 1 Forecast Evaluation & Phase 2 Digital Twin Data Feed Builder.

Produces judge-ready, volume-weighted supply-chain metrics on the 28-day Test set:
- Volume-Weighted (Pooled) Daily WMAPE (headline metric)
- Volume-Weighted Weekly (7-Day) WMAPE (store-SKU and 10-store network replenishment level)
- Forecast Bias (%) = sum(forecast - actual) / sum(actual)
- Internal diagnostics: unweighted Avg / Median article WMAPE, MAE, RMSE

Also builds two clean Phase 2 handoff Parquet datasets:
1. ``data/processed/digital_twin_demand_feed.parquet`` — 56-day (8-week) combined
   Val + Test feed with actual POS sales, XGBoost forecast, 28d trend, sell_price,
   and event/SNAP/price signals.
2. ``data/processed/sku_risk_profile.parquet`` — 140-SKU profile combining leakage-free
   Validation forecast error std dev (sigma_error for Dynamic Safety Stock), bias,
   and Syntetos-Boylan ADI/CV² demand classification.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

import config
from src.demand_forecasting.eda.eda import save_eda_table
from src.demand_forecasting.model_training.train_model import compute_metrics
from src.logger import get_logger


logger = get_logger("evaluate_model")

FEATURE_CONTEXT_COLS = [
    "date",
    "store_id",
    "item_id",
    "state_id",
    "sell_price",
    "event_name",
    "is_event",
    "event_in_10_days",
    "snap_active",
    "price_change_pct",
]


def add_week_bucket(pdf: pd.DataFrame) -> pd.DataFrame:
    """Assign 7-day replenishment week buckets (0..3 for 28d, 0..7 for 56d) from min date."""
    out = pdf.copy()
    out["date"] = pd.to_datetime(out["date"])
    min_date = out["date"].min()
    out["week_bucket"] = ((out["date"] - min_date).dt.days // 7).astype(int)
    return out


def compute_bias_pct(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Compute signed Forecast Bias (%): positive = over-forecast, negative = under-forecast."""
    total_actual = float(np.sum(actual))
    if total_actual <= 0:
        return np.nan
    return round(float(np.sum(forecast - actual)) / total_actual * 100.0, 4)


def compute_supply_chain_metrics(grp: pd.DataFrame) -> dict[str, float]:
    """Compute volume-weighted daily WMAPE, weekly 7d WMAPE, network weekly WMAPE, and bias."""
    actual = grp["sales"].to_numpy()
    forecast = grp["final_forecast"].to_numpy()
    trend = grp["trend_forecast_28_days"].to_numpy()

    daily_xgb = compute_metrics(actual, forecast)
    daily_trend = compute_metrics(actual, trend)
    bias_pct = compute_bias_pct(actual, forecast)

    # 7-day store-SKU weekly replenishment bucket WMAPE
    weekly_store = grp.groupby(["store_id", "item_id", "week_bucket"], as_index=False)[
        ["sales", "final_forecast", "trend_forecast_28_days"]
    ].sum()
    weekly_xgb = compute_metrics(
        weekly_store["sales"].to_numpy(),
        weekly_store["final_forecast"].to_numpy(),
    )
    weekly_trend = compute_metrics(
        weekly_store["sales"].to_numpy(),
        weekly_store["trend_forecast_28_days"].to_numpy(),
    )

    # 7-day network-level (all 10 stores aggregated per article per week) WMAPE
    weekly_net = grp.groupby(["item_id", "week_bucket"], as_index=False)[
        ["sales", "final_forecast", "trend_forecast_28_days"]
    ].sum()
    net_weekly_xgb = compute_metrics(
        weekly_net["sales"].to_numpy(),
        weekly_net["final_forecast"].to_numpy(),
    )
    net_weekly_trend = compute_metrics(
        weekly_net["sales"].to_numpy(),
        weekly_net["trend_forecast_28_days"].to_numpy(),
    )

    return {
        "actual_units": round(float(np.sum(actual)), 2),
        "forecast_units": round(float(np.sum(forecast)), 2),
        "forecast_bias_pct": bias_pct,
        "pooled_daily_wmape_pct": daily_xgb["wmape_pct"],
        "trend_daily_wmape_pct": daily_trend["wmape_pct"],
        "pooled_weekly_wmape_pct": weekly_xgb["wmape_pct"],
        "trend_weekly_wmape_pct": weekly_trend["wmape_pct"],
        "network_weekly_wmape_pct": net_weekly_xgb["wmape_pct"],
        "trend_network_weekly_wmape_pct": net_weekly_trend["wmape_pct"],
        "weekly_wmape_improvement_pts": round(weekly_trend["wmape_pct"] - weekly_xgb["wmape_pct"], 4),
        "rmse": daily_xgb["rmse"],
        "mae": daily_xgb["mae"],
    }


def evaluate_per_article(pred_pdf: pd.DataFrame) -> pd.DataFrame:
    """Compute daily, weekly, network-weekly WMAPE, and bias per unique article."""
    rows = []
    for (cat_id, dept_id, item_id), grp in pred_pdf.groupby(["cat_id", "dept_id", "item_id"]):
        metrics = compute_supply_chain_metrics(grp)
        rows.append({"cat_id": cat_id, "dept_id": dept_id, "item_id": item_id, **metrics})
    return pd.DataFrame(rows).sort_values(["dept_id", "pooled_weekly_wmape_pct"])


def evaluate_by_group(
    pred_pdf: pd.DataFrame,
    article_pdf: pd.DataFrame,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Compute headline volume-weighted metrics + internal unweighted article diagnostics."""
    if group_col is None:
        m = compute_supply_chain_metrics(pred_pdf)
        m["group"] = "OVERALL"
        m["num_articles"] = int(article_pdf["item_id"].nunique())
        m["diag_avg_article_daily_wmape_pct"] = round(float(article_pdf["pooled_daily_wmape_pct"].mean()), 4)
        m["diag_median_article_weekly_wmape_pct"] = round(float(article_pdf["pooled_weekly_wmape_pct"].median()), 4)
        return pd.DataFrame([m])

    rows = []
    for grp_val, grp in pred_pdf.groupby(group_col):
        m = compute_supply_chain_metrics(grp)
        art_sub = article_pdf[article_pdf[group_col] == grp_val]
        m[group_col] = grp_val
        m["num_articles"] = int(len(art_sub))
        m["diag_avg_article_daily_wmape_pct"] = round(float(art_sub["pooled_daily_wmape_pct"].mean()), 4)
        m["diag_median_article_weekly_wmape_pct"] = round(float(art_sub["pooled_weekly_wmape_pct"].median()), 4)
        rows.append(m)

    cols_order = [group_col, "num_articles"] + [
        c for c in rows[0].keys() if c not in {group_col, "num_articles"}
    ]
    return pd.DataFrame(rows)[cols_order].sort_values("pooled_weekly_wmape_pct")


def build_digital_twin_demand_feed() -> pd.DataFrame:
    """Combine 56-day Val + Test predictions with price, event, and SNAP context for Phase 2."""
    val_pred = pd.read_parquet(config.VAL_PREDICTIONS_PARQUET_PATH)
    test_pred = pd.read_parquet(config.TEST_PREDICTIONS_PARQUET_PATH)
    val_pred["split"] = "val"
    test_pred["split"] = "test"
    preds = pd.concat([val_pred, test_pred], ignore_index=True)
    preds["date"] = pd.to_datetime(preds["date"])

    val_feat = pd.read_parquet(config.VAL_FEATURES_PARQUET_PATH, columns=FEATURE_CONTEXT_COLS)
    test_feat = pd.read_parquet(config.TEST_FEATURES_PARQUET_PATH, columns=FEATURE_CONTEXT_COLS)
    feat_ctx = pd.concat([val_feat, test_feat], ignore_index=True)
    feat_ctx["date"] = pd.to_datetime(feat_ctx["date"])

    feed = preds.merge(feat_ctx, on=["date", "store_id", "item_id"], how="left")
    feed = feed.sort_values(["date", "store_id", "item_id"]).reset_index(drop=True)

    config.DIGITAL_TWIN_DEMAND_FEED_PATH.parent.mkdir(parents=True, exist_ok=True)
    feed.to_parquet(config.DIGITAL_TWIN_DEMAND_FEED_PATH, index=False)
    logger.info(
        "Saved 56-day Digital Twin demand feed -> %s (%s rows, %d days, %s -> %s)",
        config.DIGITAL_TWIN_DEMAND_FEED_PATH,
        f"{len(feed):,}",
        feed["date"].nunique(),
        feed["date"].min().date(),
        feed["date"].max().date(),
    )
    return feed


def build_sku_risk_profile(feed_pdf: pd.DataFrame) -> pd.DataFrame:
    """Build 140-SKU risk & safety-stock profile using leakage-free Validation errors + ADI/CV²."""
    val_only = add_week_bucket(feed_pdf[feed_pdf["split"] == "val"])
    rows = []

    for (cat_id, dept_id, item_id), grp in val_only.groupby(["cat_id", "dept_id", "item_id"]):
        store_day_err = grp["sales"].to_numpy() - grp["final_forecast"].to_numpy()
        net_daily = grp.groupby("date", as_index=False)[["sales", "final_forecast"]].sum()
        net_err = net_daily["sales"].to_numpy() - net_daily["final_forecast"].to_numpy()

        weekly_store = grp.groupby(["store_id", "week_bucket"], as_index=False)[
            ["sales", "final_forecast"]
        ].sum()
        val_weekly_m = compute_metrics(
            weekly_store["sales"].to_numpy(),
            weekly_store["final_forecast"].to_numpy(),
        )

        rows.append(
            {
                "cat_id": cat_id,
                "dept_id": dept_id,
                "item_id": item_id,
                "avg_sell_price": round(float(grp["sell_price"].mean()), 4),
                "val_avg_network_daily_sales": round(float(net_daily["sales"].mean()), 4),
                "val_error_std_store_day": round(float(np.std(store_day_err, ddof=1)), 4),
                "val_error_std_network_daily": round(float(np.std(net_err, ddof=1)), 4),
                "val_bias_pct": compute_bias_pct(grp["sales"].to_numpy(), grp["final_forecast"].to_numpy()),
                "val_weekly_wmape_pct": val_weekly_m["wmape_pct"],
            }
        )

    risk_pdf = pd.DataFrame(rows)

    intermittency_path = config.EDA_CSV_DIR / "eda_11_bullwhip_demand_intermittency.csv"
    if intermittency_path.exists():
        interm = pd.read_csv(intermittency_path)[["item_id", "adi", "cv2", "demand_class"]]
        risk_pdf = risk_pdf.merge(interm, on="item_id", how="left")

    risk_pdf = risk_pdf.sort_values(["dept_id", "item_id"]).reset_index(drop=True)
    risk_pdf.to_parquet(config.SKU_RISK_PROFILE_PATH, index=False)
    save_eda_table(risk_pdf, "sku_risk_profile")
    logger.info("Saved 140-SKU risk profile -> %s", config.SKU_RISK_PROFILE_PATH)
    return risk_pdf


def run_polished_evaluation() -> None:
    """Run volume-weighted evaluation (Daily, Weekly, Network-Weekly, Bias) + Phase 2 feeds."""
    try:
        logger.info("Loading Test predictions from %s...", config.TEST_PREDICTIONS_PARQUET_PATH)
        test_pdf = add_week_bucket(pd.read_parquet(config.TEST_PREDICTIONS_PARQUET_PATH))

        article_pdf = evaluate_per_article(test_pdf)
        overall_pdf = evaluate_by_group(test_pdf, article_pdf, group_col=None)
        cat_pdf = evaluate_by_group(test_pdf, article_pdf, group_col="cat_id")
        dept_pdf = evaluate_by_group(test_pdf, article_pdf, group_col="dept_id")

        save_eda_table(article_pdf, "model_test_eval_per_article")
        save_eda_table(overall_pdf, "model_test_headline_overall")
        save_eda_table(cat_pdf, "model_test_headline_by_cat")
        save_eda_table(dept_pdf, "model_test_headline_by_dept")

        logger.info("=== HEADLINE OVERALL METRICS (28-Day Test) ===")
        logger.info("\n%s", overall_pdf.to_string(index=False))

        logger.info("=== HEADLINE VOLUME-WEIGHTED METRICS BY CATEGORY ===")
        logger.info(
            "\n%s",
            cat_pdf[
                [
                    "cat_id",
                    "actual_units",
                    "forecast_units",
                    "forecast_bias_pct",
                    "pooled_daily_wmape_pct",
                    "pooled_weekly_wmape_pct",
                    "network_weekly_wmape_pct",
                    "weekly_wmape_improvement_pts",
                ]
            ].to_string(index=False),
        )

        logger.info("=== HEADLINE VOLUME-WEIGHTED METRICS BY DEPARTMENT ===")
        logger.info(
            "\n%s",
            dept_pdf[
                [
                    "dept_id",
                    "actual_units",
                    "forecast_units",
                    "forecast_bias_pct",
                    "pooled_daily_wmape_pct",
                    "pooled_weekly_wmape_pct",
                    "network_weekly_wmape_pct",
                    "weekly_wmape_improvement_pts",
                ]
            ].to_string(index=False),
        )

        logger.info("Building Phase 2 Digital Twin 56-day feed & 140-SKU risk profile...")
        feed_pdf = build_digital_twin_demand_feed()
        build_sku_risk_profile(feed_pdf)
        logger.info("Phase 1 polish & Phase 2 data handoff completed successfully!")
    except Exception:
        logger.exception("Polished evaluation failed.")
        raise


if __name__ == "__main__":
    run_polished_evaluation()
