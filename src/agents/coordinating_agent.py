"""Agent 4: Coordinating Agent & End-to-End 4-Agent Control Tower Orchestrator.

Responsibilities:
1. Synthesize outputs from Agent 1 (Demand & Signal), Agent 2 (Inventory & Planning),
   and Agent 3 (Simulation / Digital Twin).
2. Produce concrete, quantified **Procurement Adjustments** (Retail/Warehouse/Distributor)
   and **Production Adjustments** (Factory) directly from the Digital Twin traces.
3. Generate an auditable Executive S&OP Decision Brief via Google AI Studio Gemini
   (with a deterministic template backup so offline runs never fail).
4. Expose ``run_control_tower(...)`` as the single unified entry point for both
   Dashboard Mode (structured sliders/presets) and Chatbot Mode (natural language).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

import config
from src.agents.demand_signal_agent import run_demand_signal_agent
from src.agents.inventory_planning_agent import generate_candidate_policies
from src.agents.llm_client import call_gemini_text
from src.agents.simulation_agent import run_simulation_agent
from src.digital_twin import load_supply_chain_config, load_twin_inputs
from src.logger import get_logger
from src.prompts.coordinating_prompt import (
    COORDINATING_SYSTEM_PROMPT,
    build_coordinating_user_prompt,
)


logger = get_logger("coordinating_agent")


def build_coordinated_action_plan(demand_brief: dict, sim_result: dict) -> dict:
    """Compute concrete Procurement & Production adjustment metrics from Mode A vs. Mode B traces."""
    trace_a = sim_result["mode_a_trace"]
    trace_b = sim_result["best_mode_b_trace"]
    best_pol = sim_result["best_policy_config"]
    best_kpi = sim_result["best_mode_b_kpis"]
    mode_a_kpi = sim_result["mode_a_kpis"]

    fac_peak_a = float(trace_a["factory_order"].max())
    fac_peak_b = float(trace_b["factory_order"].max())
    fac_peak_red_pct = round((fac_peak_a - fac_peak_b) / fac_peak_a * 100.0, 1) if fac_peak_a > 0 else 0.0

    wh_peak_a = float(trace_a["regional_warehouse_order"].max())
    wh_peak_b = float(trace_b["regional_warehouse_order"].max())
    wh_peak_red_pct = round((wh_peak_a - wh_peak_b) / wh_peak_a * 100.0, 1) if wh_peak_a > 0 else 0.0

    procurement_adjustments = {
        "shared_forecast_broadcast": True,
        "retail_avg_daily_order_units": round(float(trace_b["retail_store_order"].mean()), 1),
        "warehouse_avg_daily_order_units": round(float(trace_b["regional_warehouse_order"].mean()), 1),
        "warehouse_peak_order_reduction_pct": wh_peak_red_pct,
        "distributor_avg_daily_order_units": round(float(trace_b["distributor_order"].mean()), 1),
        "smoothing_alpha": best_pol["smoothing_alpha"],
        "dynamic_safety_stock_z": best_pol["service_level_z"],
        "prebuild_days": best_pol["prebuild_days"],
        "cross_store_transfer_share_pct": round(best_pol["transfer_share"] * 100.0, 1),
        "total_transfer_units_used": round(float(trace_b["transfer_units"].sum()), 1),
        "expedite_transport_enabled": best_pol["expedite_transport"],
    }

    production_adjustments = {
        "factory_avg_daily_production_units": round(float(trace_b["factory_order"].mean()), 1),
        "factory_peak_order_mode_a_units": round(fac_peak_a, 1),
        "factory_peak_order_mode_b_units": round(fac_peak_b, 1),
        "factory_peak_order_reduction_pct": fac_peak_red_pct,
        "factory_bullwhip_mode_a": mode_a_kpi["factory_bullwhip"],
        "factory_bullwhip_mode_b": best_kpi["factory_bullwhip"],
        "factory_bullwhip_reduction_pct": best_kpi["bullwhip_reduction_pct"],
        "overtime_allowed": best_pol["allow_overtime"],
        "overtime_cost_mode_a_usd": mode_a_kpi["overtime_cost_usd"],
        "overtime_cost_mode_b_usd": best_kpi["overtime_cost_usd"],
    }

    return {
        "procurement_adjustments": procurement_adjustments,
        "production_adjustments": production_adjustments,
    }


def _build_deterministic_memo(demand_brief: dict, sim_result: dict, action_plan: dict) -> str:
    """Fallback plain-English executive brief when Gemini API is disabled or unavailable."""
    ma = sim_result["mode_a_kpis"]
    mb = sim_result["best_mode_b_kpis"]
    proc = action_plan["procurement_adjustments"]
    prod = action_plan["production_adjustments"]
    scope_txt = ", ".join(f"{k}={v}" for k, v in demand_brief["scope"].items()) if demand_brief["scope"] else "all stores and products"
    overtime_txt = "extra overtime shifts are enabled if needed" if prod["overtime_allowed"] else "expensive factory overtime is completely avoided"
    expedite_txt = "faster expedited shipping is used to bypass delays" if proc["expedite_transport_enabled"] else "standard low-cost shipping is kept (no expensive rush freight)"
    return (
        f"### 1. What Happened & Our Recommendation ({mb['decision_tier']})\n"
        f"Under **{demand_brief['shock_cfg']['label']}** for **{scope_txt}**, traditional disconnected ordering "
        f"(Mode A) causes wild factory order swings (**{ma['factory_bullwhip']:.2f}x** larger than real customer demand). "
        f"Our coordinated AI plan cuts those swings by **{mb['bullwhip_reduction_pct']:.1f}%** while keeping shelves stocked.\n\n"
        f"### 2. Action Plan for Stores & Warehouses (Purchasing)\n"
        f"- **Share one customer forecast** across Stores, Warehouses, Distributors, and the Factory so teams stop guessing and panic-ordering.\n"
        f"- **Hold a smart safety cushion** (~{proc['prebuild_days']:.1f} days of early buffer before busy/disrupted periods) and shift up to **{proc['cross_store_transfer_share_pct']:.0f}%** of needed stock between stores.\n"
        f"- **Shipping:** {expedite_txt}, cutting warehouse order spikes by **{proc['warehouse_peak_order_reduction_pct']:.1f}%**.\n\n"
        f"### 3. Action Plan for the Factory (Production)\n"
        f"- **Run a steady daily schedule** averaging **{prod['factory_avg_daily_production_units']:.1f} units/day** instead of swinging up to {prod['factory_peak_order_mode_a_units']:.1f} units/day (**-{prod['factory_peak_order_reduction_pct']:.1f}%** smaller peak).\n"
        f"- **Capacity:** {overtime_txt} (overtime cost drops from **${prod['overtime_cost_mode_a_usd']:,.2f}** to **${prod['overtime_cost_mode_b_usd']:,.2f}**).\n\n"
        f"### 4. Bottom-Line Business Impact (Sales, Costs & Profit)\n"
        f"- **Customer Orders Filled:** {ma['fill_rate_pct']:.1f}% → **{mb['fill_rate_pct']:.1f}%** (protects **${mb['lost_revenue_saved_usd']:,.2f}** in sales).\n"
        f"- **Supply Chain Costs:** ${ma['total_sc_cost_usd']:,.2f} → **${mb['total_sc_cost_usd']:,.2f}** (saves **${mb['sc_cost_savings_usd']:,.2f}**).\n"
        f"- **Net Profit & Margin:** ${ma['net_profit_usd']:,.2f} ({ma['net_profit_margin_pct']:.1f}%) → "
        f"**${mb['net_profit_usd']:,.2f} ({mb['net_profit_margin_pct']:.1f}%)** — an extra **${mb['net_profit_gain_usd']:+,.2f}** in profit ({mb['margin_delta_pts']:+.1f} pts margin)."
    )


def run_coordinating_agent(
    demand_brief: dict,
    sim_result: dict,
    use_llm_memo: bool = True,
) -> dict:
    """Execute Agent 4 to produce the final coordinated Procurement & Production plan + memo."""
    action_plan = build_coordinated_action_plan(demand_brief, sim_result)
    memo_source = "deterministic_template"
    executive_memo = _build_deterministic_memo(demand_brief, sim_result, action_plan)

    if use_llm_memo:
        user_prompt = build_coordinating_user_prompt(demand_brief, sim_result, action_plan)
        llm_memo = call_gemini_text(
            COORDINATING_SYSTEM_PROMPT,
            user_prompt,
            model_override=config.ADVISOR_GEMINI_MODEL,
        )
        if llm_memo:
            executive_memo = llm_memo
            memo_source = f"gemini_api ({config.ADVISOR_GEMINI_MODEL})"

    logger.info(
        "Agent 4 complete | memo_source=%s | recommended='%s' (%s) | net_profit_gain=$%+.2f",
        memo_source,
        sim_result["best_policy_name"],
        sim_result["best_mode_b_kpis"]["decision_tier"],
        sim_result["best_mode_b_kpis"]["net_profit_gain_usd"],
    )

    return {
        "agent": "Coordinating Agent",
        "recommended_policy_name": sim_result["best_policy_name"],
        "decision_tier": sim_result["best_mode_b_kpis"]["decision_tier"],
        "procurement_adjustments": action_plan["procurement_adjustments"],
        "production_adjustments": action_plan["production_adjustments"],
        "tier_representatives": sim_result["tier_representatives"],
        "executive_memo": executive_memo,
        "memo_source": memo_source,
    }


def run_control_tower(
    mode: str = "dashboard",
    scope: dict | None = None,
    preset_key: str | None = None,
    shock_cfg: dict | None = None,
    user_query: str | None = None,
    custom_policy: dict | None = None,
    use_llm: bool = True,
    feed_df: pd.DataFrame | None = None,
    risk_df: pd.DataFrame | None = None,
    sc_config: dict | None = None,
) -> dict:
    """Run the full 4-Agent AI Control Tower end-to-end (Dashboard OR Chatbot mode)."""
    sc_config = sc_config or load_supply_chain_config()
    if feed_df is None or risk_df is None:
        feed_df, risk_df = load_twin_inputs()

    demand_brief = run_demand_signal_agent(
        mode=mode,
        scope=scope,
        preset_key=preset_key,
        shock_cfg=shock_cfg,
        user_query=user_query,
        feed_df=feed_df,
        risk_df=risk_df,
        sc_config=sc_config,
    )
    candidates = generate_candidate_policies(
        demand_brief,
        sc_config=sc_config,
        custom_policy=custom_policy,
    )
    sim_result = run_simulation_agent(
        demand_brief,
        candidates,
        sc_config=sc_config,
        enable_llm_fallback=use_llm,
        enable_llm_summary=False,
    )
    coordination = run_coordinating_agent(
        demand_brief,
        sim_result,
        use_llm_memo=use_llm,
    )

    return {
        "demand_brief": demand_brief,
        "candidate_policies": candidates,
        "simulation": sim_result,
        "coordination": coordination,
    }


if __name__ == "__main__":
    # End-to-end live verification in CHATBOT mode
    result = run_control_tower(
        mode="chatbot",
        user_query="What happens if demand for FOODS_3 in CA_3 jumps 30% for the next 14 days while our factory has a 10 day delivery delay?",
        use_llm=True,
    )
    logger.info(
        "\n=== AGENT 4 EXECUTIVE S&OP MEMO (source=%s) ===\n%s",
        result["coordination"]["memo_source"],
        result["coordination"]["executive_memo"],
    )
