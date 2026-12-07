"""4-Tier Asymmetric Beer Game Digital Twin fed by Kaggle M5 demand & XGBoost forecasts.

Simulates end-to-end daily inventory, orders, shipments, backorders, lost sales,
perishability spoilage, freight/expedite costs, factory overtime, and full retail P&L
across four asymmetric tiers:
    Retail Store -> Regional Warehouse -> Distributor -> Manufacturer / Factory

Compares:
- Mode A (Traditional Siloed): Reactive EMA on incoming orders, panic safety stock,
  order batching/MOQs, and rationing shortage-gaming.
- Mode B (AI-Coordinated Policy): Shared XGBoost POS forecast across all 4 tiers,
  dynamic safety stock (z * sigma_error * sqrt(L)), order smoothing, pre-building,
  cross-store transfers, and optional expedited transport / overtime trade-offs.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

import config
from src.demand_forecasting.eda.eda import save_eda_table
from src.logger import get_logger


logger = get_logger("digital_twin")

TIER_ORDER = ["retail_store", "regional_warehouse", "distributor", "factory"]


def load_supply_chain_config(config_path: Path = config.SUPPLY_CHAIN_CONFIG_PATH) -> dict:
    """Load asymmetric tier, category, priority, and shock parameters from JSON."""
    with open(config_path, encoding="utf-8") as fh:
        return json.load(fh)


def load_twin_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the 56-day Digital Twin demand feed and 140-SKU risk profile Parquets."""
    feed_df = pd.read_parquet(config.DIGITAL_TWIN_DEMAND_FEED_PATH)
    risk_df = pd.read_parquet(config.SKU_RISK_PROFILE_PATH)
    return feed_df, risk_df


def prepare_scope_demand_series(
    feed_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    scope: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Filter feed & risk profile to a scope (cat/dept/store/state/item) and aggregate daily."""
    sub_feed = feed_df.copy()
    sub_risk = risk_df.copy()
    scope = scope or {}

    for col in ["cat_id", "dept_id", "store_id", "state_id", "item_id"]:
        val = scope.get(col)
        if val and col in sub_feed.columns:
            sub_feed = sub_feed[sub_feed[col] == val]
        if val and col in sub_risk.columns:
            sub_risk = sub_risk[sub_risk[col] == val]

    if sub_feed.empty:
        raise ValueError(f"No demand rows found for scope={scope}")

    sub_feed["revenue_proxy"] = sub_feed["sales"] * sub_feed["sell_price"]
    daily = (
        sub_feed.groupby("date", as_index=False)
        .agg(
            actual_demand=("sales", "sum"),
            shared_forecast=("final_forecast", "sum"),
            trend_baseline=("trend_forecast_28_days", "sum"),
            total_rev=("revenue_proxy", "sum"),
            avg_price=("sell_price", "mean"),
            event_in_10_days=("event_in_10_days", "max"),
            snap_active=("snap_active", "max"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["day_idx"] = np.arange(1, len(daily) + 1)
    daily["unit_price"] = np.where(
        daily["actual_demand"] > 0,
        daily["total_rev"] / daily["actual_demand"],
        daily["avg_price"],
    )

    # Combine per-item forecast error std (RSS across items, scaled by store fraction)
    n_stores_in_scope = max(1, int(sub_feed["store_id"].nunique()))
    store_scale = math.sqrt(n_stores_in_scope / 10.0)
    if not sub_risk.empty and "val_error_std_network_daily" in sub_risk.columns:
        sigma_error = float(
            np.sqrt(np.sum(np.square(sub_risk["val_error_std_network_daily"].fillna(0.0))))
        ) * store_scale
    else:
        sigma_error = float(daily["actual_demand"].std(ddof=1)) * 0.25

    dominant_cat = str(sub_feed.groupby("cat_id")["sales"].sum().idxmax())
    meta = {
        "scope": scope,
        "dominant_cat": dominant_cat,
        "num_series": int(sub_feed.groupby(["store_id", "item_id"]).ngroups),
        "num_days": int(len(daily)),
        "avg_unit_price": round(float(daily["unit_price"].mean()), 4),
        "baseline_daily_demand": round(float(daily["trend_baseline"].head(14).mean()), 4),
        "sigma_error": round(max(sigma_error, 0.1), 4),
    }
    return daily, meta


def apply_external_shock(
    daily_df: pd.DataFrame,
    shock_cfg: dict | None = None,
    mode: str = "mode_a",
) -> pd.DataFrame:
    """Apply demand multiplier and flag active shock window on the daily demand table."""
    df = daily_df.copy()
    shock = shock_cfg or {}
    mult = float(shock.get("demand_multiplier", 1.0))
    start_day = int(shock.get("shock_start_day", 15))
    duration = int(shock.get("shock_duration_days", 0))
    end_day = start_day + duration - 1

    in_shock = (df["day_idx"] >= start_day) & (df["day_idx"] <= end_day) if duration > 0 else pd.Series(False, index=df.index)
    df["in_shock"] = in_shock
    df["shock_lead_warning"] = (
        (df["day_idx"] >= max(1, start_day - 5)) & (df["day_idx"] <= end_day)
        if duration > 0
        else False
    )

    df["pos_demand"] = np.where(in_shock, df["actual_demand"] * mult, df["actual_demand"])

    # In Mode B, Demand & Signal Agent incorporates detected demand surge into shared forecast
    if mode == "mode_b" and duration > 0 and mult != 1.0:
        df["effective_forecast"] = np.where(in_shock, df["shared_forecast"] * mult, df["shared_forecast"])
    else:
        df["effective_forecast"] = df["shared_forecast"]

    return df


def classify_decision_tier(
    factory_bullwhip: float,
    fill_rate_pct: float,
    priorities_cfg: dict,
) -> str:
    """Classify a simulation outcome into the 3-Tier Executive Priority Hierarchy."""
    t1 = priorities_cfg["tier_1_ideal"]
    t2 = priorities_cfg["tier_2_stability_first"]
    t3 = priorities_cfg["tier_3_revenue_first"]

    if factory_bullwhip <= t1["max_factory_bullwhip_ratio"] and fill_rate_pct >= t1["min_fill_rate_pct"]:
        return "Tier 1 — Ideal Win"
    if factory_bullwhip <= t2["max_factory_bullwhip_ratio"] and fill_rate_pct >= t2["min_fill_rate_pct"]:
        return "Tier 2 — Stability-First"
    if factory_bullwhip <= t3["max_factory_bullwhip_ratio"] and fill_rate_pct >= t3["min_fill_rate_pct"]:
        return "Tier 3 — Demand/Revenue-First"
    return "Non-Compliant"


def _compute_bullwhip_ratio(orders: np.ndarray, pos_demand: np.ndarray) -> float:
    """Compute Bullwhip Ratio = Var(Orders) / Var(POS Demand)."""
    pos_var = float(np.var(pos_demand, ddof=1))
    if pos_var <= 1e-9:
        return 1.0
    return round(float(np.var(orders, ddof=1)) / pos_var, 4)


def simulate_supply_chain(
    daily_df: pd.DataFrame,
    scope_meta: dict,
    sc_config: dict,
    mode: str = "mode_a",
    shock_cfg: dict | None = None,
    policy_override: dict | None = None,
) -> dict:
    """Run a 56-day deterministic 4-tier asymmetric Digital Twin simulation."""
    sim_df = apply_external_shock(daily_df, shock_cfg=shock_cfg, mode=mode)
    shock = shock_cfg or {}
    tiers_cfg = sc_config["tiers"]
    cat_cfg = sc_config["categories"][scope_meta["dominant_cat"]]
    mode_a_cfg = sc_config["mode_a_siloed_behavior"]
    policy = {**sc_config["mode_b_default_policy"], **(policy_override or {})}

    base_demand = max(1.0, scope_meta["baseline_daily_demand"])
    sigma_error = scope_meta["sigma_error"]
    tariff_pct = float(shock.get("tariff_cogs_increase_pct", 0.0))
    tier_delays = shock.get("tier_lead_time_delays", {})
    shock_transport_cap = float(shock.get("transport_capacity_ratio", 1.0))
    shock_freight_mult = float(shock.get("freight_cost_multiplier", 1.0))

    # Initialize steady-state warm-start per tier (arrivals scheduled for t = 0..lt-1)
    state = {}
    for tier in TIER_ORDER:
        tcfg = tiers_cfg[tier]
        lt = int(tcfg["base_lead_time_days"])
        init_inv = base_demand * float(tcfg["initial_days_of_cover"])
        pipeline = defaultdict(float)
        for d in range(0, lt):
            pipeline[d] = base_demand
        state[tier] = {
            "on_hand": init_inv,
            "backorder": 0.0,
            "pipeline": pipeline,
            "ema_demand": base_demand,
            "smoothed_fc": base_demand,
            "prev_order": base_demand,
            "new_shortfall": 0.0,
        }

    records = []
    totals = defaultdict(float)
    tier_orders_history = {tier: [] for tier in TIER_ORDER}

    for t in range(len(sim_df)):
        row = sim_df.iloc[t]
        day_num = int(row["day_idx"])
        pos_demand = float(row["pos_demand"])
        shared_fc = float(row["effective_forecast"])
        unit_price = float(row["unit_price"])
        in_shock = bool(row["in_shock"])
        shock_warning = bool(row["shock_lead_warning"]) or bool(row["event_in_10_days"])

        transport_cap_ratio = shock_transport_cap if in_shock else 1.0
        freight_mult = shock_freight_mult if in_shock else 1.0
        active_tariff = tariff_pct if in_shock else 0.0

        # 1. Receive scheduled pipeline deliveries for day t
        for tier in TIER_ORDER:
            arriving = state[tier]["pipeline"].pop(t, 0.0)
            state[tier]["on_hand"] += arriving

        # 2. Retail Store fulfills end-customer POS demand (lost sales, optional cross-store transfer)
        retail_cfg = tiers_cfg["retail_store"]
        retail_sold = min(state["retail_store"]["on_hand"], pos_demand)
        state["retail_store"]["on_hand"] -= retail_sold
        shortfall = max(0.0, pos_demand - retail_sold)

        transfer_units = 0.0
        transfer_cost = 0.0
        if mode == "mode_b" and shortfall > 0.0 and policy["transfer_share"] > 0.0:
            transfer_units = min(shortfall, pos_demand * float(policy["transfer_share"]))
            retail_sold += transfer_units
            shortfall -= transfer_units
            transfer_cost = transfer_units * unit_price * float(policy["transfer_cost_pct_of_price"])

        lost_sales = shortfall
        retail_cogs_unit = unit_price * float(retail_cfg["cogs_pct_of_retail_price"]) * (1.0 + active_tariff)
        day_revenue = retail_sold * unit_price
        day_lost_revenue = lost_sales * unit_price
        day_cogs = retail_sold * retail_cogs_unit
        day_lost_goodwill = lost_sales * unit_price * float(retail_cfg["lost_sale_goodwill_penalty_pct_of_price"])

        # 3. Determine orders from downstream to upstream and fulfill upstream tiers
        incoming_order_for_next = 0.0
        day_holding = 0.0
        day_spoilage = 0.0
        day_freight = 0.0
        day_overtime = 0.0
        day_backorder_pen = 0.0

        day_rec = {
            "day_idx": day_num,
            "date": row["date"],
            "pos_demand": pos_demand,
            "shared_forecast": shared_fc,
            "retail_sold": retail_sold,
            "lost_sales": lost_sales,
            "transfer_units": transfer_units,
        }

        for idx, tier in enumerate(TIER_ORDER):
            tcfg = tiers_cfg[tier]
            st = state[tier]
            base_lt = int(tcfg["base_lead_time_days"])
            delay_days = int(tier_delays.get(tier, 0)) if in_shock else 0
            expedite_on = bool(mode == "mode_b" and policy.get("expedite_transport", False))
            eff_lt = base_lt + delay_days
            if expedite_on:
                eff_lt = max(1, int(round(eff_lt * (1.0 - float(tcfg["expedite_lead_time_reduction_pct"])))))

            # Upstream tiers fulfill incoming order from tier directly below
            if idx > 0:
                total_req = incoming_order_for_next + st["backorder"]
                max_ship = st["on_hand"] * transport_cap_ratio
                shipped = min(total_req, max_ship)
                st["on_hand"] -= shipped
                unfilled = max(0.0, total_req - shipped)
                st["new_shortfall"] = max(0.0, incoming_order_for_next - shipped)
                st["backorder"] = unfilled

                downstream_tier = TIER_ORDER[idx - 1]
                ds_cfg = tiers_cfg[downstream_tier]
                ds_base_lt = int(ds_cfg["base_lead_time_days"])
                ds_delay = int(tier_delays.get(downstream_tier, 0)) if in_shock else 0
                ds_lt = ds_base_lt + ds_delay
                if expedite_on:
                    ds_lt = max(1, int(round(ds_lt * (1.0 - float(ds_cfg["expedite_lead_time_reduction_pct"])))))
                state[downstream_tier]["pipeline"][t + ds_lt] += shipped

                freight_rate = float(ds_cfg["shipment_cost_pct_of_price"]) * freight_mult
                if expedite_on:
                    freight_rate *= float(ds_cfg["expedite_freight_multiplier"])
                day_freight += shipped * unit_price * freight_rate
                day_backorder_pen += unfilled * unit_price * float(tcfg.get("backorder_daily_penalty_pct_of_price", 0.005))

                observed_signal = incoming_order_for_next
            else:
                observed_signal = pos_demand

            # Compute replenishment order for this tier
            in_transit = sum(st["pipeline"].values())
            inv_position = st["on_hand"] + in_transit - st["backorder"]
            init_cover = float(tcfg["initial_days_of_cover"])

            if mode == "mode_a":
                alpha = float(mode_a_cfg["order_ema_alpha"])
                st["ema_demand"] = alpha * observed_signal + (1.0 - alpha) * st["ema_demand"]
                panic_mult = float(mode_a_cfg["panic_safety_stock_multiplier"]) if st["on_hand"] < base_demand * (init_cover * 0.6) else 1.0
                target_stock = st["ema_demand"] * (base_lt + init_cover * panic_mult)
                gaming_boost = st["new_shortfall"] * float(mode_a_cfg["shortage_gaming_inflation_factor"])
                raw_order = max(
                    0.0,
                    st["ema_demand"] + float(mode_a_cfg["inventory_adjustment_gain"]) * (target_stock - inv_position) + gaming_boost,
                )
                raw_order = min(raw_order, base_demand * 3.0)

                review_cycle = int(tcfg["order_review_cycle_days"])
                if mode_a_cfg["order_batching_enabled"] and review_cycle > 1:
                    if day_num % review_cycle == 0:
                        moq = base_demand * float(tcfg["moq_days_of_demand"])
                        batched = raw_order * review_cycle
                        order_qty = min(
                            base_demand * review_cycle * 2.5,
                            math.ceil(batched / max(1.0, moq)) * moq if batched > 0 else 0.0,
                        )
                    else:
                        order_qty = 0.0
                else:
                    order_qty = raw_order
            else:
                # Mode B: APIOBPCS smoothed shared forecast + Dynamic Safety Stock + gradual pre-build
                st["smoothed_fc"] = 0.25 * shared_fc + 0.75 * st["smoothed_fc"]
                z_val = float(policy["service_level_z"])
                dyn_ss = z_val * sigma_error * math.sqrt(max(1, eff_lt))
                prebuild_target = st["smoothed_fc"] * float(policy["prebuild_days"]) if (in_shock or row["shock_lead_warning"]) else 0.0
                target_stock = st["smoothed_fc"] * (eff_lt + init_cover * 0.6) + dyn_ss + prebuild_target
                smooth_alpha = float(policy["smoothing_alpha"])
                desired_order = max(0.0, st["smoothed_fc"] + smooth_alpha * (target_stock - inv_position))
                damping = 0.35 if tier != "factory" else 0.25
                order_qty = damping * desired_order + (1.0 - damping) * st["prev_order"]

            # Factory production capacity & overtime accounting
            if tier == "factory":
                reg_cap = base_demand * float(tcfg["regular_capacity_multiplier"])
                ot_cap = base_demand * float(tcfg["overtime_capacity_multiplier"])
                max_cap = ot_cap if (mode == "mode_a" or policy.get("allow_overtime", True)) else reg_cap
                produced = min(order_qty, max_cap)
                overtime_units = max(0.0, produced - reg_cap)
                idle_units = max(0.0, reg_cap * 0.75 - produced)

                fac_cogs = unit_price * float(tcfg["cogs_pct_of_retail_price"]) * (1.0 + active_tariff)
                day_overtime += overtime_units * fac_cogs * float(tcfg["overtime_cost_premium_pct"])
                day_overtime += idle_units * fac_cogs * float(tcfg.get("idle_capacity_penalty_pct_of_cogs", 0.08))
                st["pipeline"][t + eff_lt] += produced
                actual_order_placed = produced
            else:
                actual_order_placed = order_qty

            st["prev_order"] = actual_order_placed
            tier_orders_history[tier].append(actual_order_placed)
            incoming_order_for_next = actual_order_placed

            # Holding cost (with storage capacity overflow penalty) & perishability spoilage
            tier_cogs = unit_price * float(tcfg["cogs_pct_of_retail_price"]) * (1.0 + active_tariff)
            daily_hold_rate = (float(tcfg["annual_holding_cost_pct"]) + float(tcfg["shrinkage_annual_pct"])) / 365.0
            cap_units = base_demand * float(tcfg["storage_capacity_days_of_cover"])
            normal_inv = min(st["on_hand"], cap_units)
            overflow_inv = max(0.0, st["on_hand"] - cap_units)
            day_holding += (
                normal_inv * tier_cogs * daily_hold_rate
                + overflow_inv * tier_cogs * daily_hold_rate * float(tcfg["overflow_holding_penalty_multiplier"])
            )

            shelf_cap = base_demand * float(cat_cfg["shelf_life_days"])
            if tier in {"retail_store", "regional_warehouse"} and st["on_hand"] > shelf_cap:
                spoiled = (st["on_hand"] - shelf_cap) * float(cat_cfg["excess_daily_spoilage_rate"])
                st["on_hand"] -= spoiled
                day_spoilage += spoiled * tier_cogs

            day_rec[f"{tier}_inv"] = round(st["on_hand"], 2)
            day_rec[f"{tier}_order"] = round(actual_order_placed, 2)
            day_rec[f"{tier}_backorder"] = round(st["backorder"], 2)

        day_sc_cost = day_holding + day_spoilage + day_freight + transfer_cost + day_overtime + day_backorder_pen + day_lost_goodwill
        day_net_profit = day_revenue - day_cogs - day_sc_cost

        day_rec["holding_cost"] = round(day_holding, 2)
        day_rec["spoilage_cost"] = round(day_spoilage, 2)
        day_rec["freight_cost"] = round(day_freight, 2)
        day_rec["transfer_cost"] = round(transfer_cost, 2)
        day_rec["overtime_cost"] = round(day_overtime, 2)
        day_rec["total_sc_cost"] = round(day_sc_cost, 2)
        day_rec["net_profit"] = round(day_net_profit, 2)
        records.append(day_rec)

        totals["demand"] += pos_demand
        totals["sold"] += retail_sold
        totals["lost_sales"] += lost_sales
        totals["transfer_units"] += transfer_units
        totals["gross_revenue"] += day_revenue
        totals["lost_revenue"] += day_lost_revenue
        totals["cogs"] += day_cogs
        totals["holding_cost"] += day_holding
        totals["spoilage_cost"] += day_spoilage
        totals["freight_cost"] += day_freight
        totals["transfer_cost"] += transfer_cost
        totals["overtime_cost"] += day_overtime
        totals["backorder_penalty"] += day_backorder_pen
        totals["lost_goodwill"] += day_lost_goodwill
        totals["total_sc_cost"] += day_sc_cost
        totals["net_profit"] += day_net_profit

    trace_df = pd.DataFrame(records)
    pos_arr = trace_df["pos_demand"].to_numpy()

    bullwhip = {
        tier: _compute_bullwhip_ratio(np.array(tier_orders_history[tier]), pos_arr)
        for tier in TIER_ORDER
    }
    fill_rate = (totals["sold"] / totals["demand"] * 100.0) if totals["demand"] > 0 else 100.0
    net_margin = (totals["net_profit"] / totals["gross_revenue"] * 100.0) if totals["gross_revenue"] > 0 else 0.0
    priority_tier = classify_decision_tier(
        bullwhip["factory"], fill_rate, sc_config["decision_priorities"]
    )

    kpis = {
        "mode": mode,
        "policy_name": "Traditional_Siloed_Mode_A" if mode == "mode_a" else policy["policy_name"],
        "decision_tier": priority_tier,
        "retail_bullwhip": bullwhip["retail_store"],
        "warehouse_bullwhip": bullwhip["regional_warehouse"],
        "distributor_bullwhip": bullwhip["distributor"],
        "factory_bullwhip": bullwhip["factory"],
        "fill_rate_pct": round(fill_rate, 2),
        "total_demand_units": round(totals["demand"], 1),
        "total_sold_units": round(totals["sold"], 1),
        "total_lost_sales_units": round(totals["lost_sales"], 1),
        "gross_revenue_usd": round(totals["gross_revenue"], 2),
        "lost_revenue_usd": round(totals["lost_revenue"], 2),
        "cogs_usd": round(totals["cogs"], 2),
        "holding_cost_usd": round(totals["holding_cost"], 2),
        "spoilage_cost_usd": round(totals["spoilage_cost"], 2),
        "freight_cost_usd": round(totals["freight_cost"], 2),
        "transfer_cost_usd": round(totals["transfer_cost"], 2),
        "overtime_cost_usd": round(totals["overtime_cost"], 2),
        "backorder_penalty_usd": round(totals["backorder_penalty"], 2),
        "total_sc_cost_usd": round(totals["total_sc_cost"], 2),
        "net_profit_usd": round(totals["net_profit"], 2),
        "net_profit_margin_pct": round(net_margin, 2),
    }
    return {"kpis": kpis, "daily_trace": trace_df}


def compare_mode_a_vs_mode_b(
    daily_df: pd.DataFrame,
    scope_meta: dict,
    sc_config: dict,
    shock_cfg: dict | None = None,
    policy_override: dict | None = None,
) -> dict:
    """Run Mode A and Mode B side by side and compute exact P&L & Bullwhip deltas."""
    res_a = simulate_supply_chain(daily_df, scope_meta, sc_config, mode="mode_a", shock_cfg=shock_cfg)
    res_b = simulate_supply_chain(
        daily_df, scope_meta, sc_config, mode="mode_b", shock_cfg=shock_cfg, policy_override=policy_override
    )
    ka, kb = res_a["kpis"], res_b["kpis"]
    deltas = {
        "factory_bullwhip_reduction_pct": (
            round((ka["factory_bullwhip"] - kb["factory_bullwhip"]) / ka["factory_bullwhip"] * 100.0, 2)
            if ka["factory_bullwhip"] > 0
            else 0.0
        ),
        "fill_rate_gain_pts": round(kb["fill_rate_pct"] - ka["fill_rate_pct"], 2),
        "lost_revenue_saved_usd": round(ka["lost_revenue_usd"] - kb["lost_revenue_usd"], 2),
        "sc_cost_savings_usd": round(ka["total_sc_cost_usd"] - kb["total_sc_cost_usd"], 2),
        "net_profit_gain_usd": round(kb["net_profit_usd"] - ka["net_profit_usd"], 2),
        "margin_delta_pts": round(kb["net_profit_margin_pct"] - ka["net_profit_margin_pct"], 2),
    }
    return {"mode_a": res_a, "mode_b": res_b, "deltas": deltas}


def run_digital_twin_benchmark() -> None:
    """Smoke-test Mode A vs. Mode B across Organic Baseline and Combined Crisis on FOODS_3."""
    try:
        sc_config = load_supply_chain_config()
        feed_df, risk_df = load_twin_inputs()
        scope = {"dept_id": "FOODS_3"}
        daily_df, meta = prepare_scope_demand_series(feed_df, risk_df, scope=scope)
        logger.info("Prepared 56-day scope series: %s", meta)

        summary_rows = []
        for preset_key in ["organic_baseline", "demand_surge_30pct", "combined_crisis"]:
            shock_cfg = sc_config["external_shock_presets"][preset_key]
            comp = compare_mode_a_vs_mode_b(daily_df, meta, sc_config, shock_cfg=shock_cfg)
            for label_key in ["mode_a", "mode_b"]:
                row = {"scenario": preset_key, **comp[label_key]["kpis"]}
                summary_rows.append(row)
            logger.info(
                "[%s] Mode A vs Mode B -> Factory Bullwhip: %.2fx -> %.2fx (%+.1f%%) | Fill Rate: %.2f%% -> %.2f%% | Net Profit Δ: $%+.2f | Margin Δ: %+.2f pts",
                preset_key,
                comp["mode_a"]["kpis"]["factory_bullwhip"],
                comp["mode_b"]["kpis"]["factory_bullwhip"],
                -comp["deltas"]["factory_bullwhip_reduction_pct"],
                comp["mode_a"]["kpis"]["fill_rate_pct"],
                comp["mode_b"]["kpis"]["fill_rate_pct"],
                comp["deltas"]["net_profit_gain_usd"],
                comp["deltas"]["margin_delta_pts"],
            )

        summary_df = pd.DataFrame(summary_rows)
        save_eda_table(summary_df, "digital_twin_mode_a_vs_b_benchmark")
        logger.info("Digital Twin benchmark completed successfully!")
    except Exception:
        logger.exception("Digital Twin benchmark failed.")
        raise


if __name__ == "__main__":
    run_digital_twin_benchmark()
