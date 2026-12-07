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
from src.agents.llm_client import call_llm_json, traceable_op
from src.agents.simulation_agent import run_simulation_agent
from src.digital_twin import (
    load_supply_chain_config,
    load_twin_inputs,
    prepare_scope_demand_series,
)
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


def _build_deterministic_advice(demand_brief: dict, sim_result: dict, action_plan: dict) -> dict:
    """Fixed 5-field plain-English executive advice structure (zero randomness)."""
    ma = sim_result["mode_a_kpis"]
    mb = sim_result["best_mode_b_kpis"]
    proc = action_plan["procurement_adjustments"]
    prod = action_plan["production_adjustments"]
    scope_txt = (
        ", ".join(f"{k}={v}" for k, v in demand_brief["scope"].items())
        if demand_brief["scope"]
        else "All 10 Stores & 140 Products"
    )
    overtime_txt = (
        "Allow flexible overtime shifts only when needed"
        if prod["overtime_allowed"]
        else "Avoid expensive factory overtime completely"
    )
    expedite_txt = (
        "Use faster rush shipping to bypass transit delays"
        if proc["expedite_transport_enabled"]
        else "Keep standard low-cost shipping (no rush freight surcharges)"
    )

    return {
        "headline_verdict": (
            f"Approve the AI-Coordinated Plan ({mb['decision_tier']}) for {scope_txt}: "
            f"it cuts factory order swings by {mb['bullwhip_reduction_pct']:.1f}% while keeping "
            f"{mb['fill_rate_pct']:.1f}% of customer demand in stock."
        ),
        "risk_alert": (
            f"Under traditional disconnected ordering (Mode A), factory orders swing "
            f"{ma['factory_bullwhip']:.2f}x wider than real customer demand, resulting in "
            f"${ma['lost_revenue_usd']:,.2f} in lost sales and ${ma['total_sc_cost_usd']:,.2f} in supply chain costs."
        ),
        "store_and_warehouse_actions": [
            (
                f"Share one unified customer demand forecast across stores, warehouses, distributors, and the factory, "
                f"holding ~{proc['prebuild_days']:.1f} days of early buffer ahead of busy periods "
                f"(cuts warehouse order spikes by {proc['warehouse_peak_order_reduction_pct']:.1f}%)."
            ),
            (
                f"{expedite_txt}, and allow up to {proc['cross_store_transfer_share_pct']:.0f}% stock sharing "
                f"between stores to cover local shortfalls without triggering new factory orders."
            ),
        ],
        "factory_actions": [
            (
                f"Keep daily factory output steady around {prod['factory_avg_daily_production_units']:.1f} units/day, "
                f"cutting peak order spikes from {prod['factory_peak_order_mode_a_units']:.1f} down to "
                f"{prod['factory_peak_order_mode_b_units']:.1f} units/day (-{prod['factory_peak_order_reduction_pct']:.1f}%)."
            ),
            (
                f"{overtime_txt} (overtime cost moves from ${prod['overtime_cost_mode_a_usd']:,.2f} to "
                f"${prod['overtime_cost_mode_b_usd']:,.2f}) and reduce factory Bullwhip from "
                f"{ma['factory_bullwhip']:.2f}x to {mb['factory_bullwhip']:.2f}x."
            ),
        ],
        "financial_tradeoff": (
            f"Protects ${mb['lost_revenue_saved_usd']:,.2f} in lost sales and saves ${mb['sc_cost_savings_usd']:,.2f} "
            f"in supply chain costs, moving Net Profit from ${ma['net_profit_usd']:,.2f} ({ma['net_profit_margin_pct']:.1f}% margin) "
            f"to ${mb['net_profit_usd']:,.2f} ({mb['net_profit_margin_pct']:.1f}% margin, {mb['net_profit_gain_usd']:+,.2f} net gain)."
        ),
    }


def _format_advice_markdown(advice: dict, lang: str = "en") -> str:
    """Render the fixed 5-field structured advice into a uniform Markdown brief (EN or DE)."""
    sw_bullets = "\n".join(f"- {b}" for b in advice["store_and_warehouse_actions"])
    fac_bullets = "\n".join(f"- {b}" for b in advice["factory_actions"])
    if lang == "de":
        return (
            f"**Empfehlung:** {advice['headline_verdict']}\n\n"
            f"**Risiko bei traditioneller Bestellung (Modus A):** {advice['risk_alert']}\n\n"
            f"**Filialen & Lager (Einkauf):**\n{sw_bullets}\n\n"
            f"**Werk (Produktion):**\n{fac_bullets}\n\n"
            f"**Finanzielles Ergebnis (Umsatz, Kosten & Gewinn):** {advice['financial_tradeoff']}"
        )
    return (
        f"**Recommendation:** {advice['headline_verdict']}\n\n"
        f"**Traditional Risk (Mode A):** {advice['risk_alert']}\n\n"
        f"**Stores & Warehouses (Purchasing):**\n{sw_bullets}\n\n"
        f"**Factory (Production):**\n{fac_bullets}\n\n"
        f"**Bottom-Line Financial Impact:** {advice['financial_tradeoff']}"
    )


def _validate_structured_advice(raw: dict | None) -> dict | None:
    """Ensure Gemini returned all 5 required deterministic fields with clean types."""
    if not isinstance(raw, dict):
        return None
    req_str = ["headline_verdict", "risk_alert", "financial_tradeoff"]
    req_list = ["store_and_warehouse_actions", "factory_actions"]
    if not all(isinstance(raw.get(k), str) and raw[k].strip() for k in req_str):
        return None
    if not all(isinstance(raw.get(k), list) and len(raw[k]) >= 1 for k in req_list):
        return None
    return {
        "headline_verdict": raw["headline_verdict"].strip(),
        "risk_alert": raw["risk_alert"].strip(),
        "store_and_warehouse_actions": [str(x).strip() for x in raw["store_and_warehouse_actions"][:2]],
        "factory_actions": [str(x).strip() for x in raw["factory_actions"][:2]],
        "financial_tradeoff": raw["financial_tradeoff"].strip(),
    }


@traceable_op(name="Agent 4: Coordinating Executive Advisor", run_type="chain")
def run_coordinating_agent(
    demand_brief: dict,
    sim_result: dict,
    use_llm_memo: bool = True,
    llm_model: str | None = None,
) -> dict:
    """Execute Agent 4 to produce the deterministic 5-field Procurement & Production advice."""
    action_plan = build_coordinated_action_plan(demand_brief, sim_result)
    lang = demand_brief.get("response_language", "en")
    memo_source = "deterministic_structured"
    structured_advice = _build_deterministic_advice(demand_brief, sim_result, action_plan)

    if use_llm_memo and llm_model != "offline":
        advisor_model = llm_model or getattr(config, "DEFAULT_LLM_MODEL", "gpt-4.1")
        user_prompt = build_coordinating_user_prompt(demand_brief, sim_result, action_plan)
        llm_raw, used_model = call_llm_json(
            COORDINATING_SYSTEM_PROMPT,
            user_prompt,
            temperature=0.0,
            model_override=advisor_model,
        )
        validated = _validate_structured_advice(llm_raw)
        if validated is not None:
            structured_advice = validated
            memo_source = f"llm_structured ({used_model})"

    executive_memo = _format_advice_markdown(structured_advice, lang=lang)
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
        "structured_advice": structured_advice,
        "executive_memo": executive_memo,
        "memo_source": memo_source,
    }


def run_surging_articles_batch(
    demand_brief: dict,
    feed_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    sc_config: dict,
    top_n: int = 8,
) -> pd.DataFrame:
    """Auto-run the Digital Twin on the top XGBoost-flagged surging articles inside the current scope."""
    surge_df = demand_brief.get("surge_scan_df")
    if surge_df is None or surge_df.empty:
        return pd.DataFrame()

    # Prioritize real ML-detected Demand Surges; if none, show top highest-lift articles
    flagged = surge_df[surge_df["forecast_signal"] == "Demand Surge"].head(top_n)
    if flagged.empty:
        flagged = surge_df.head(min(top_n, 5))

    base_scope = {k: v for k, v in demand_brief["scope"].items() if k != "item_id"}
    shock_cfg = demand_brief["shock_cfg"]
    rows = []

    for _, art_row in flagged.iterrows():
        art_scope = {**base_scope, "item_id": art_row["item_id"]}
        try:
            art_daily, art_meta = prepare_scope_demand_series(
                feed_df,
                risk_df,
                scope=art_scope,
                horizon_days=int(demand_brief["scope_meta"].get("num_days", 56)),
            )
            art_brief = {
                **demand_brief,
                "scope": art_scope,
                "scope_meta": art_meta,
                "daily_demand_df": art_daily,
            }
            art_policies = generate_candidate_policies(art_brief, sc_config=sc_config)
            art_sim = run_simulation_agent(
                art_brief,
                art_policies,
                sc_config=sc_config,
                enable_llm_fallback=False,
                enable_llm_summary=False,
            )
            ma = art_sim["mode_a_kpis"]
            mb = art_sim["best_mode_b_kpis"]
            pol = art_sim["best_policy_config"]

            action_note = (
                f"Smooth orders + {pol['prebuild_days']:.1f}d buffer"
                + (" + rush shipping" if pol["expedite_transport"] else "")
                + (f" + {int(pol['transfer_share'] * 100)}% transfer" if pol["transfer_share"] > 0 else "")
            )
            rows.append(
                {
                    "Article": art_row["item_id"],
                    "Department": art_row["dept_id"],
                    "Forecast Signal": art_row["forecast_signal"],
                    "Forecast Surge (%)": art_row["forecast_surge_pct"],
                    "Demand Pattern": art_row["demand_pattern"],
                    "Mode A Bullwhip": f"{ma['factory_bullwhip']:.2f}x",
                    "Mode B Bullwhip": f"{mb['factory_bullwhip']:.2f}x",
                    "Fill Rate (%)": mb["fill_rate_pct"],
                    "Net Profit Gain ($)": mb["net_profit_gain_usd"],
                    "Recommended Action": action_note,
                }
            )
        except Exception as exc:
            logger.warning("Skipping article %s in batch runner: %s", art_row["item_id"], exc)

    return pd.DataFrame(rows)


@traceable_op(name="Bullwhip AI Control Tower", run_type="chain")
def run_control_tower(
    mode: str = "dashboard",
    scope: dict | None = None,
    preset_key: str | None = None,
    shock_cfg: dict | None = None,
    user_query: str | None = None,
    custom_policy: dict | None = None,
    use_llm: bool = True,
    llm_model: str | None = None,
    response_language: str = "en",
    horizon_days: int = 56,
    feed_df: pd.DataFrame | None = None,
    risk_df: pd.DataFrame | None = None,
    sc_config: dict | None = None,
) -> dict:
    """Run the full 4-Agent AI Control Tower end-to-end (Dashboard OR Multilingual Chatbot)."""
    sc_config = sc_config or load_supply_chain_config()
    if feed_df is None or risk_df is None:
        feed_df, risk_df = load_twin_inputs()

    effective_use_llm = bool(use_llm and llm_model != "offline")

    demand_brief = run_demand_signal_agent(
        mode=mode,
        scope=scope,
        preset_key=preset_key,
        shock_cfg=shock_cfg,
        user_query=user_query,
        feed_df=feed_df,
        risk_df=risk_df,
        sc_config=sc_config,
        llm_model=llm_model,
        response_language=response_language,
        horizon_days=horizon_days,
    )
    if demand_brief.get("guardrail_blocked"):
        logger.warning(
            "Control Tower halted by guardrail (%s): %s",
            demand_brief.get("guardrail_category"),
            demand_brief.get("guardrail_reason"),
        )
        return {
            "guardrail_blocked": True,
            "guardrail_category": demand_brief.get("guardrail_category"),
            "guardrail_reason": demand_brief.get("guardrail_reason"),
            "entity_not_found": False,
            "demand_brief": demand_brief,
            "candidate_policies": [],
            "simulation": None,
            "coordination": None,
            "surging_articles_table": pd.DataFrame(),
        }
    if demand_brief.get("entity_not_found"):
        logger.warning("Control Tower halted — entity not found: %s", demand_brief.get("entity_error_message"))
        return {
            "guardrail_blocked": False,
            "entity_not_found": True,
            "entity_error_message": demand_brief.get("entity_error_message"),
            "demand_brief": demand_brief,
            "candidate_policies": [],
            "simulation": None,
            "coordination": None,
            "surging_articles_table": pd.DataFrame(),
        }
    candidates = generate_candidate_policies(
        demand_brief,
        sc_config=sc_config,
        custom_policy=custom_policy,
    )
    sim_result = run_simulation_agent(
        demand_brief,
        candidates,
        sc_config=sc_config,
        enable_llm_fallback=effective_use_llm,
        enable_llm_summary=False,
    )
    coordination = run_coordinating_agent(
        demand_brief,
        sim_result,
        use_llm_memo=effective_use_llm,
        llm_model=llm_model,
    )
    surging_articles_table = run_surging_articles_batch(
        demand_brief,
        feed_df=feed_df,
        risk_df=risk_df,
        sc_config=sc_config,
        top_n=8,
    )

    return {
        "demand_brief": demand_brief,
        "candidate_policies": candidates,
        "simulation": sim_result,
        "coordination": coordination,
        "surging_articles_table": surging_articles_table,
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
