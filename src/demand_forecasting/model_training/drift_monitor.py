"""Forecast Surge Scanner, Reality Scorecard, and Model Health (Drift) Monitor.

Connects Phase 1's CUDA XGBoost predictions directly to Phase 2's 4-Agent Control Twin
and Phase 3's Forecast Reality & Model Health dashboard using plain business KPIs:
- Forecast Accuracy (%) = 100% - Weekly WMAPE
- Forecast Bias (%) = Over-forecasting (+) vs. Under-forecasting (-)
- Model Health Status = Healthy / Watch / Retrain Needed
- Auto-Detected Surging Articles per Store, Department, or Category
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


logger = get_logger("drift_monitor")

PLAIN_DEMAND_LABELS = {
    "Smooth": "Steady",
    "Erratic": "Spiky",
    "Intermittent": "Occasional",
    "Lumpy": "Unpredictable",
}


def filter_feed_by_scope(feed_df: pd.DataFrame, scope: dict | None = None) -> pd.DataFrame:
    """Filter the 56-day Digital Twin demand feed by any combination of scope keys."""
    sub = feed_df.copy()
    for col, val in (scope or {}).items():
        if val and col in sub.columns:
            sub = sub[sub[col] == val]
    return sub


def scan_forecast_surges(
    feed_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    scope: dict | None = None,
    surge_threshold_pct: float = getattr(config, "FORECAST_SURGE_THRESHOLD_PCT", 15.0),
) -> pd.DataFrame:
    """Detect articles with real XGBoost-forecasted demand surges or drops within a scope.

    Compares each article's forecasted daily volume on the Test window against its
    28-day historical trend baseline to flag genuine ML-predicted surges automatically.
    """
    sub = filter_feed_by_scope(feed_df, scope)
    if sub.empty:
        return pd.DataFrame()

    test_sub = sub[sub["split"] == "test"].copy()
    if test_sub.empty:
        test_sub = sub.copy()

    daily_art = (
        test_sub.groupby(["cat_id", "dept_id", "item_id", "date"], as_index=False)
        .agg(
            actual_units=("sales", "sum"),
            forecast_units=("final_forecast", "sum"),
            trend_units=("trend_forecast_28_days", "sum"),
            avg_price=("sell_price", "mean"),
            event_days=("event_in_10_days", "max"),
            snap_days=("snap_active", "max"),
        )
    )

    rows = []
    for (cat_id, dept_id, item_id), grp in daily_art.groupby(["cat_id", "dept_id", "item_id"]):
        base_daily = float(grp["trend_units"].mean())
        fc_daily = float(grp["forecast_units"].mean())
        peak_fc_daily = float(grp["forecast_units"].max())
        actual_total = float(grp["actual_units"].sum())
        fc_total = float(grp["forecast_units"].sum())

        if base_daily > 0.05:
            surge_pct = (fc_daily - base_daily) / base_daily * 100.0
            peak_lift_pct = (peak_fc_daily - base_daily) / base_daily * 100.0
        else:
            surge_pct = 0.0
            peak_lift_pct = 0.0

        if surge_pct >= surge_threshold_pct or peak_lift_pct >= 45.0:
            signal = "Demand Surge"
        elif surge_pct <= -surge_threshold_pct:
            signal = "Demand Drop"
        else:
            signal = "Normal"

        rows.append(
            {
                "item_id": item_id,
                "dept_id": dept_id,
                "cat_id": cat_id,
                "baseline_daily_units": round(base_daily, 2),
                "forecast_daily_units": round(fc_daily, 2),
                "peak_forecast_daily_units": round(peak_fc_daily, 2),
                "forecast_surge_pct": round(surge_pct, 1),
                "peak_day_lift_pct": round(peak_lift_pct, 1),
                "test_actual_28d": round(actual_total, 1),
                "test_forecast_28d": round(fc_total, 1),
                "avg_price_usd": round(float(grp["avg_price"].mean()), 2),
                "forecast_signal": signal,
            }
        )

    surge_df = pd.DataFrame(rows)
    if not risk_df.empty and "demand_class" in risk_df.columns:
        surge_df = surge_df.merge(
            risk_df[["item_id", "demand_class", "val_bias_pct"]],
            on="item_id",
            how="left",
        )
        surge_df["demand_pattern"] = surge_df["demand_class"].map(PLAIN_DEMAND_LABELS).fillna("Steady")
    else:
        surge_df["demand_pattern"] = "Steady"

    return surge_df.sort_values(
        by=["forecast_surge_pct", "peak_day_lift_pct"], ascending=[False, False]
    ).reset_index(drop=True)


def compute_weekly_accuracy_and_drift(
    feed_df: pd.DataFrame,
    scope: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compute week-by-week Forecast Accuracy (%) & Bias (%) across all 8 weeks (Val -> Test)."""
    sub = filter_feed_by_scope(feed_df, scope)
    if sub.empty:
        return pd.DataFrame(), {"health_status": "No Data"}

    sub["date"] = pd.to_datetime(sub["date"])
    min_date = sub["date"].min()
    sub["week_num"] = ((sub["date"] - min_date).dt.days // 7) + 1

    weekly_rows = []
    for wk, grp in sub.groupby("week_num"):
        split_label = "Validation" if wk <= 4 else "Test (Live)"
        art_wk = grp.groupby("item_id", as_index=False)[
            ["sales", "final_forecast", "trend_forecast_28_days"]
        ].sum()

        xgb_m = compute_metrics(art_wk["sales"].to_numpy(), art_wk["final_forecast"].to_numpy())
        trend_m = compute_metrics(art_wk["sales"].to_numpy(), art_wk["trend_forecast_28_days"].to_numpy())
        actual_sum = float(art_wk["sales"].sum())
        fc_sum = float(art_wk["final_forecast"].sum())
        bias_pct = ((fc_sum - actual_sum) / actual_sum * 100.0) if actual_sum > 0 else 0.0

        acc_pct = max(0.0, 100.0 - xgb_m["wmape_pct"])
        trend_acc_pct = max(0.0, 100.0 - trend_m["wmape_pct"])

        weekly_rows.append(
            {
                "week_num": int(wk),
                "week_label": f"Week {int(wk)} ({'Val' if wk <= 4 else 'Test'})",
                "period": split_label,
                "week_start": grp["date"].min().strftime("%Y-%m-%d"),
                "actual_units": round(actual_sum, 1),
                "forecast_units": round(fc_sum, 1),
                "forecast_accuracy_pct": round(acc_pct, 2),
                "trend_accuracy_pct": round(trend_acc_pct, 2),
                "accuracy_gain_pts": round(acc_pct - trend_acc_pct, 2),
                "forecast_bias_pct": round(bias_pct, 2),
            }
        )

    wk_df = pd.DataFrame(weekly_rows)
    val_wks = wk_df[wk_df["week_num"] <= 4]
    test_wks = wk_df[wk_df["week_num"] > 4]

    val_acc = float(val_wks["forecast_accuracy_pct"].mean()) if not val_wks.empty else 0.0
    test_acc = float(test_wks["forecast_accuracy_pct"].mean()) if not test_wks.empty else 0.0
    acc_drift = round(test_acc - val_acc, 2)
    test_bias = round(float(test_wks["forecast_bias_pct"].mean()), 2) if not test_wks.empty else 0.0

    if acc_drift < -6.0 or abs(test_bias) > 10.0:
        health_status = "Retrain Needed"
        health_note = "Accuracy dropped noticeably or forecast bias exceeded 10%. Schedule model retraining."
    elif acc_drift < -3.0 or abs(test_bias) > 5.0:
        health_status = "Watch"
        health_note = "Minor drift detected between validation and recent weeks. Monitor closely."
    else:
        health_status = "Healthy"
        health_note = "Forecast accuracy and bias remain stable across recent weeks. No retraining needed."

    summary = {
        "val_avg_accuracy_pct": round(val_acc, 2),
        "test_avg_accuracy_pct": round(test_acc, 2),
        "accuracy_drift_pts": acc_drift,
        "test_avg_bias_pct": test_bias,
        "health_status": health_status,
        "health_note": health_note,
    }
    return wk_df, summary


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and recent distributions."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) < 20 or len(actual) < 20:
        return 0.0
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    exp_pct = np.histogram(expected, bins=quantiles)[0] / len(expected)
    act_pct = np.histogram(actual, bins=quantiles)[0] / len(actual)
    exp_pct = np.clip(exp_pct, 1e-4, None)
    act_pct = np.clip(act_pct, 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_feature_drift_summary(feed_df: pd.DataFrame) -> pd.DataFrame:
    """Check data drift between Validation (Weeks 1-4) and Test (Weeks 5-8) on key business signals."""
    val_df = feed_df[feed_df["split"] == "val"]
    test_df = feed_df[feed_df["split"] == "test"]

    checks = [
        ("Customer Daily Sales", "sales"),
        ("Product Selling Price ($)", "sell_price"),
        ("28-Day Demand Trend", "trend_forecast_28_days"),
        ("XGBoost Forecast", "final_forecast"),
    ]
    rows = []
    for label, col in checks:
        v_arr = val_df[col].to_numpy(dtype=float)
        t_arr = test_df[col].to_numpy(dtype=float)
        psi = _compute_psi(v_arr, t_arr)
        v_mean = float(np.nanmean(v_arr))
        t_mean = float(np.nanmean(t_arr))
        shift_pct = ((t_mean - v_mean) / v_mean * 100.0) if abs(v_mean) > 1e-6 else 0.0

        if psi > 0.25:
            status = "Retrain Needed"
        elif psi > 0.10:
            status = "Watch"
        else:
            status = "Healthy"

        rows.append(
            {
                "signal": label,
                "val_avg": round(v_mean, 3),
                "test_avg": round(t_mean, 3),
                "mean_shift_pct": round(shift_pct, 2),
                "drift_score_psi": round(psi, 4),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def compute_article_reality_scorecard(
    feed_df: pd.DataFrame,
    scope: dict | None = None,
) -> pd.DataFrame:
    """Compare Actual vs. XGBoost Forecast per article on the 28-day Test period."""
    sub = filter_feed_by_scope(feed_df, scope)
    test_sub = sub[sub["split"] == "test"].copy()
    if test_sub.empty:
        return pd.DataFrame()

    test_sub["date"] = pd.to_datetime(test_sub["date"])
    min_d = test_sub["date"].min()
    test_sub["wk"] = ((test_sub["date"] - min_d).dt.days // 7).astype(int)

    rows = []
    for (cat_id, dept_id, item_id), grp in test_sub.groupby(["cat_id", "dept_id", "item_id"]):
        wk_grp = grp.groupby("wk", as_index=False)[["sales", "final_forecast"]].sum()
        m = compute_metrics(wk_grp["sales"].to_numpy(), wk_grp["final_forecast"].to_numpy())
        actual_sum = float(grp["sales"].sum())
        fc_sum = float(grp["final_forecast"].sum())
        bias_pct = ((fc_sum - actual_sum) / actual_sum * 100.0) if actual_sum > 0 else 0.0
        acc_pct = max(0.0, 100.0 - m["wmape_pct"])

        if abs(bias_pct) <= 10.0:
            bias_status = "On Target"
        elif bias_pct > 10.0:
            bias_status = "Over-Forecasting"
        else:
            bias_status = "Under-Forecasting"

        rows.append(
            {
                "item_id": item_id,
                "dept_id": dept_id,
                "cat_id": cat_id,
                "actual_28d_units": round(actual_sum, 1),
                "forecast_28d_units": round(fc_sum, 1),
                "forecast_accuracy_pct": round(acc_pct, 1),
                "forecast_bias_pct": round(bias_pct, 1),
                "tracking_status": bias_status,
            }
        )

    return pd.DataFrame(rows).sort_values("actual_28d_units", ascending=False).reset_index(drop=True)


def run_drift_monitor_check() -> None:
    """Smoke-test surge scanner, 8-week drift monitor, and data drift on full working subset."""
    feed_df = pd.read_parquet(config.DIGITAL_TWIN_DEMAND_FEED_PATH)
    risk_df = pd.read_parquet(config.SKU_RISK_PROFILE_PATH)

    surges = scan_forecast_surges(feed_df, risk_df, scope={"store_id": "CA_3"})
    wk_df, health = compute_weekly_accuracy_and_drift(feed_df)
    feat_drift = compute_feature_drift_summary(feed_df)
    art_reality = compute_article_reality_scorecard(feed_df)

    save_eda_table(surges, "forecast_surge_scanner_ca3")
    save_eda_table(wk_df, "model_health_weekly_drift")
    save_eda_table(feat_drift, "model_health_feature_drift")
    save_eda_table(art_reality, "model_test_article_reality")

    n_surges = int((surges["forecast_signal"] == "Demand Surge").sum())
    logger.info("CA_3 Auto-Surge Scanner: %d / %d articles flagged with real ML Demand Surge!", n_surges, len(surges))
    logger.info("Top 5 surging articles in CA_3:\n%s", surges.head(5)[["item_id", "dept_id", "forecast_surge_pct", "peak_day_lift_pct", "forecast_signal"]].to_string(index=False))
    logger.info("8-Week Model Health Summary: %s", health)
    logger.info("Data Drift Summary:\n%s", feat_drift.to_string(index=False))


if __name__ == "__main__":
    run_drift_monitor_check()
