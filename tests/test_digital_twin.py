"""Unit tests for the 4-Tier Asymmetric Beer Game Digital Twin (src/digital_twin.py)."""

from src.digital_twin import (
    compare_mode_a_vs_mode_b,
    prepare_scope_demand_series,
    simulate_supply_chain,
)


def test_prepare_scope_demand_series_respects_scope_and_horizon(twin_data):
    feed_df, risk_df, _ = twin_data
    daily_56, meta_56 = prepare_scope_demand_series(
        feed_df, risk_df, scope={"store_id": "CA_3", "dept_id": "FOODS_3"}, horizon_days=56
    )
    daily_28, _ = prepare_scope_demand_series(
        feed_df, risk_df, scope={"store_id": "CA_3", "dept_id": "FOODS_3"}, horizon_days=28
    )
    assert len(daily_56) == 56
    assert len(daily_28) == 28
    assert meta_56["dominant_cat"] == "FOODS"
    assert daily_56["actual_demand"].sum() > 0


def test_single_sku_scope_foods_1_026(twin_data):
    feed_df, risk_df, _ = twin_data
    daily, meta = prepare_scope_demand_series(
        feed_df, risk_df, scope={"store_id": "CA_3", "item_id": "FOODS_1_026"}, horizon_days=56
    )
    assert len(daily) == 56
    assert meta["dominant_cat"] == "FOODS"


def test_simulate_supply_chain_returns_all_4_tiers_and_pnl(twin_data):
    feed_df, risk_df, sc_config = twin_data
    daily, meta = prepare_scope_demand_series(
        feed_df, risk_df, scope={"store_id": "CA_3", "dept_id": "FOODS_3"}, horizon_days=56
    )
    res = simulate_supply_chain(daily, meta, sc_config, mode="mode_a")
    kpis = res["kpis"]
    trace = res["daily_trace"]

    for key in [
        "retail_bullwhip",
        "warehouse_bullwhip",
        "distributor_bullwhip",
        "factory_bullwhip",
        "fill_rate_pct",
        "total_sc_cost_usd",
        "net_profit_usd",
        "net_profit_margin_pct",
    ]:
        assert key in kpis

    assert len(trace) == 56
    assert 0.0 <= kpis["fill_rate_pct"] <= 100.0


def test_mode_b_crushes_bullwhip_vs_mode_a_on_combined_crisis(twin_data):
    feed_df, risk_df, sc_config = twin_data
    daily, meta = prepare_scope_demand_series(
        feed_df, risk_df, scope={"store_id": "CA_3", "dept_id": "FOODS_3"}, horizon_days=56
    )
    shock = sc_config["external_shock_presets"]["combined_crisis"]
    strict_smooth = {
        "policy_name": "Stability_Strict_Smooth",
        "smoothing_alpha": 0.10,
        "service_level_z": 1.65,
        "prebuild_days": 1.0,
        "transfer_share": 0.10,
        "expedite_transport": False,
        "allow_overtime": False,
    }
    comp = compare_mode_a_vs_mode_b(
        daily, meta, sc_config, shock_cfg=shock, policy_override=strict_smooth
    )
    a = comp["mode_a"]["kpis"]
    b = comp["mode_b"]["kpis"]

    assert b["factory_bullwhip"] < a["factory_bullwhip"]
    assert b["factory_bullwhip"] <= 1.5
    assert b["net_profit_usd"] > a["net_profit_usd"]
