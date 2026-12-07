"""Unit tests for Phase 1 Forecast Surge Scanner & Model Health Drift Monitor."""

from src.demand_forecasting.model_training.drift_monitor import (
    compute_article_reality_scorecard,
    compute_feature_drift_summary,
    compute_weekly_accuracy_and_drift,
    filter_feed_by_scope,
    scan_forecast_surges,
)


def test_scan_forecast_surges_runs_cleanly(twin_data):
    feed_df, risk_df, _ = twin_data
    surges = scan_forecast_surges(feed_df, risk_df, scope={"store_id": "CA_3", "dept_id": "FOODS_3"})
    assert hasattr(surges, "columns")
    assert "item_id" in surges.columns


def test_weekly_accuracy_and_drift_healthy(twin_data):
    feed_df, _, _ = twin_data
    wk_df, health = compute_weekly_accuracy_and_drift(feed_df)
    assert len(wk_df) >= 4
    assert health["health_status"] in {"Healthy", "Watch", "Retrain Needed"}
    assert health["test_avg_accuracy_pct"] > 75.0


def test_feature_drift_psi_summary(twin_data):
    feed_df, _, _ = twin_data
    scoped = filter_feed_by_scope(feed_df, {"store_id": "CA_3"})
    psi_df = compute_feature_drift_summary(scoped)
    assert not psi_df.empty
    assert len(psi_df.columns) >= 2


def test_article_reality_scorecard_covers_all_140_skus(twin_data):
    feed_df, _, _ = twin_data
    art_df = compute_article_reality_scorecard(feed_df)
    assert len(art_df) == 140
