"""Agent 3: Simulation (Digital Twin) Agent.

Responsibilities:
1. Run Mode A (Traditional Siloed) and all Mode B candidate policies from Agent 2
   through the deterministic 4-tier asymmetric Digital Twin (``src/digital_twin.py``).
2. Check convergence against the 3-Tier Executive Priority Hierarchy:
   - If Pass 1 does not find a profitable ``Tier 1 — Ideal Win``, automatically trigger
     Agent 2's fallback refinement loop (``propose_fallback_policies``) and verify
     the newly synthesized hybrid policies in the Digital Twin.
3. If Agent 1 flagged a vague disruption with ``sensitivity_delay_range`` (e.g. [3, 5, 7]
   days for "heavy snow"), run a bounded sensitivity sweep so planners see the exact range.
4. Rank all policies and return a complete ``SimulationScorecard`` (including Mode A vs.
   best Mode B daily traces and Tier 1 / Tier 2 / Tier 3 representatives) to Agent 4.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.agents.inventory_planning_agent import propose_fallback_policies
from src.agents.llm_client import call_gemini_text, traceable_op
from src.digital_twin import load_supply_chain_config, simulate_supply_chain
from src.logger import get_logger
from src.prompts.simulation_prompt import (
    SIMULATION_DIAGNOSTIC_SYSTEM_PROMPT,
    build_simulation_diagnostic_prompt,
)


logger = get_logger("simulation_agent")

TIER_PRIORITY_RANK = {
    "Tier 1 — Ideal Win": 1,
    "Tier 2 — Stability-First": 2,
    "Tier 3 — Demand/Revenue-First": 3,
    "Non-Compliant": 4,
}


def _enrich_with_mode_a_deltas(kpi: dict, mode_a_kpi: dict, policy: dict | None = None) -> dict:
    """Attach exact P&L, margin, and Bullwhip deltas vs. Mode A to a Mode B KPI dict."""
    enriched = dict(kpi)
    a_bw = float(mode_a_kpi["factory_bullwhip"])
    b_bw = float(kpi["factory_bullwhip"])
    enriched["bullwhip_reduction_pct"] = round((a_bw - b_bw) / a_bw * 100.0, 2) if a_bw > 0 else 0.0
    enriched["fill_rate_gain_pts"] = round(kpi["fill_rate_pct"] - mode_a_kpi["fill_rate_pct"], 2)
    enriched["lost_revenue_saved_usd"] = round(mode_a_kpi["lost_revenue_usd"] - kpi["lost_revenue_usd"], 2)
    enriched["sc_cost_savings_usd"] = round(mode_a_kpi["total_sc_cost_usd"] - kpi["total_sc_cost_usd"], 2)
    enriched["net_profit_gain_usd"] = round(kpi["net_profit_usd"] - mode_a_kpi["net_profit_usd"], 2)
    enriched["margin_delta_pts"] = round(kpi["net_profit_margin_pct"] - mode_a_kpi["net_profit_margin_pct"], 2)
    enriched["priority_rank"] = TIER_PRIORITY_RANK.get(kpi["decision_tier"], 4)
    if policy:
        enriched["policy_rationale"] = policy.get("rationale", "")
        enriched["expedite_transport"] = bool(policy.get("expedite_transport", False))
        enriched["allow_overtime"] = bool(policy.get("allow_overtime", True))
        enriched["smoothing_alpha"] = float(policy.get("smoothing_alpha", 0.2))
        enriched["service_level_z"] = float(policy.get("service_level_z", 1.65))
        enriched["prebuild_days"] = float(policy.get("prebuild_days", 0.0))
        enriched["transfer_share"] = float(policy.get("transfer_share", 0.0))
    return enriched


def _run_sensitivity_sweep(
    demand_brief: dict,
    best_policy: dict,
    sc_config: dict,
) -> list[dict]:
    """Run bounded delay sensitivity sweep (e.g. [3, 5, 7] days) when query is vague."""
    delay_range = demand_brief.get("sensitivity_delay_range") or []
    if not delay_range:
        return []

    sweep_rows = []
    base_shock = dict(demand_brief["shock_cfg"])
    for d in delay_range:
        test_shock = dict(base_shock)
        test_shock["shock_duration_days"] = max(int(test_shock.get("shock_duration_days", 0)), int(d))
        test_shock["tier_lead_time_delays"] = {"retail_store": int(d)}
        res_a = simulate_supply_chain(
            demand_brief["daily_demand_df"],
            demand_brief["scope_meta"],
            sc_config,
            mode="mode_a",
            shock_cfg=test_shock,
        )
        res_b = simulate_supply_chain(
            demand_brief["daily_demand_df"],
            demand_brief["scope_meta"],
            sc_config,
            mode="mode_b",
            shock_cfg=test_shock,
            policy_override=best_policy,
        )
        sweep_rows.append(
            {
                "assumed_delay_days": int(d),
                "mode_a_fill_rate_pct": res_a["kpis"]["fill_rate_pct"],
                "mode_b_fill_rate_pct": res_b["kpis"]["fill_rate_pct"],
                "mode_a_net_profit_usd": res_a["kpis"]["net_profit_usd"],
                "mode_b_net_profit_usd": res_b["kpis"]["net_profit_usd"],
                "mode_b_factory_bullwhip": res_b["kpis"]["factory_bullwhip"],
            }
        )
    logger.info("Agent 3 completed sensitivity sweep across delay_days=%s", delay_range)
    return sweep_rows


@traceable_op(name="Agent 3: 4-Tier Beer Game Simulation", run_type="tool")
def run_simulation_agent(
    demand_brief: dict,
    candidate_policies: list[dict],
    sc_config: dict | None = None,
    enable_llm_fallback: bool = True,
    enable_llm_summary: bool = False,
) -> dict:
    """Execute Digital Twin across Mode A + Mode B candidates with automatic fallback loop."""
    sc_config = sc_config or load_supply_chain_config()
    daily_df = demand_brief["daily_demand_df"]
    scope_meta = demand_brief["scope_meta"]
    shock_cfg = demand_brief["shock_cfg"]

    logger.info("Agent 3 simulating Mode A (Traditional Siloed) baseline...")
    mode_a_res = simulate_supply_chain(
        daily_df, scope_meta, sc_config, mode="mode_a", shock_cfg=shock_cfg
    )
    mode_a_kpi = mode_a_res["kpis"]

    # Pass 1: Simulate all initial candidate policies
    results_by_name: dict[str, dict] = {}
    policy_by_name: dict[str, dict] = {}
    ranked_rows: list[dict] = []

    for pol in candidate_policies:
        res_b = simulate_supply_chain(
            daily_df, scope_meta, sc_config, mode="mode_b", shock_cfg=shock_cfg, policy_override=pol
        )
        name = pol["policy_name"]
        results_by_name[name] = res_b
        policy_by_name[name] = pol
        ranked_rows.append(_enrich_with_mode_a_deltas(res_b["kpis"], mode_a_kpi, policy=pol))

    # Convergence check: Did Pass 1 find a profitable Tier 1 Ideal Win?
    has_profitable_tier1 = any(
        r["decision_tier"] == "Tier 1 — Ideal Win" and r["net_profit_usd"] > 0
        for r in ranked_rows
    )
    fallback_triggered = False
    fallback_source = "none"

    if not has_profitable_tier1:
        fallback_triggered = True
        logger.info("Pass 1 did not find a profitable Tier 1 Ideal Win; triggering Agent 2 fallback loop...")
        fb_policies, fallback_source = propose_fallback_policies(
            demand_brief,
            ranked_rows,
            sc_config=sc_config,
            use_llm=enable_llm_fallback,
        )
        for pol in fb_policies:
            name = pol["policy_name"]
            if name in results_by_name:
                name = f"{name}_fb"
                pol = {**pol, "policy_name": name}
            res_b = simulate_supply_chain(
                daily_df, scope_meta, sc_config, mode="mode_b", shock_cfg=shock_cfg, policy_override=pol
            )
            results_by_name[name] = res_b
            policy_by_name[name] = pol
            ranked_rows.append(_enrich_with_mode_a_deltas(res_b["kpis"], mode_a_kpi, policy=pol))

    # Sort strictly by Executive Priority Tier (1 -> 2 -> 3 -> 4), then highest Net Profit ($)
    ranked_rows.sort(key=lambda r: (r["priority_rank"], -r["net_profit_usd"]))
    best_kpi = ranked_rows[0]
    best_name = best_kpi["policy_name"]
    best_policy = policy_by_name[best_name]
    best_trace = results_by_name[best_name]["daily_trace"]

    # Pick best representative of each Decision Tier for side-by-side P&L trade-off display
    tier_representatives = {}
    for tier_label in [
        "Tier 1 — Ideal Win",
        "Tier 2 — Stability-First",
        "Tier 3 — Demand/Revenue-First",
    ]:
        matches = [r for r in ranked_rows if r["decision_tier"] == tier_label]
        if matches:
            tier_representatives[tier_label] = matches[0]

    sensitivity_sweep = _run_sensitivity_sweep(demand_brief, best_policy, sc_config)

    diagnostic_summary = (
        f"Mode A (Siloed) suffered {mode_a_kpi['factory_bullwhip']:.2f}x Factory Bullwhip, "
        f"{mode_a_kpi['fill_rate_pct']:.2f}% fill rate (${mode_a_kpi['lost_revenue_usd']:,.2f} lost revenue), "
        f"and ${mode_a_kpi['net_profit_usd']:,.2f} net profit. "
        f"Best Mode B policy '{best_name}' ({best_kpi['decision_tier']}) achieved "
        f"{best_kpi['factory_bullwhip']:.2f}x Bullwhip ({-best_kpi['bullwhip_reduction_pct']:+.1f}%), "
        f"{best_kpi['fill_rate_pct']:.2f}% fill rate, and ${best_kpi['net_profit_usd']:,.2f} net profit "
        f"(gain of ${best_kpi['net_profit_gain_usd']:+,.2f}, margin {best_kpi['net_profit_margin_pct']:.2f}%)."
    )
    if enable_llm_summary:
        llm_diag = call_gemini_text(
            SIMULATION_DIAGNOSTIC_SYSTEM_PROMPT,
            build_simulation_diagnostic_prompt(shock_cfg, mode_a_kpi, ranked_rows, fallback_triggered),
        )
        if llm_diag:
            diagnostic_summary = llm_diag

    scorecard_df = pd.DataFrame([mode_a_kpi] + ranked_rows)

    logger.info(
        "Agent 3 complete | evaluated=%d policies | fallback=%s (%s) | winner='%s' (%s, NetProfit=$%.2f, Bullwhip=%.2fx, Fill=%.2f%%)",
        len(ranked_rows),
        fallback_triggered,
        fallback_source,
        best_name,
        best_kpi["decision_tier"],
        best_kpi["net_profit_usd"],
        best_kpi["factory_bullwhip"],
        best_kpi["fill_rate_pct"],
    )

    return {
        "agent": "Simulation (Digital Twin) Agent",
        "mode_a_kpis": mode_a_kpi,
        "mode_a_trace": mode_a_res["daily_trace"],
        "ranked_mode_b_kpis": ranked_rows,
        "best_policy_name": best_name,
        "best_policy_config": best_policy,
        "best_mode_b_kpis": best_kpi,
        "best_mode_b_trace": best_trace,
        "tier_representatives": tier_representatives,
        "fallback_triggered": fallback_triggered,
        "fallback_source": fallback_source,
        "sensitivity_sweep": sensitivity_sweep,
        "diagnostic_summary": diagnostic_summary,
        "scorecard_df": scorecard_df,
    }


if __name__ == "__main__":
    from src.agents.demand_signal_agent import run_demand_signal_agent
    from src.agents.inventory_planning_agent import generate_candidate_policies

    brief = run_demand_signal_agent(
        mode="dashboard",
        scope={"dept_id": "FOODS_3"},
        preset_key="combined_crisis",
    )
    policies = generate_candidate_policies(brief)
    scorecard = run_simulation_agent(brief, policies, enable_llm_fallback=True, enable_llm_summary=False)

    cols = [
        "policy_name",
        "decision_tier",
        "factory_bullwhip",
        "fill_rate_pct",
        "lost_revenue_usd",
        "total_sc_cost_usd",
        "net_profit_usd",
        "net_profit_margin_pct",
    ]
    logger.info("\n=== SIMULATION SCORECARD (FOODS_3 | combined_crisis) ===\n%s", scorecard["scorecard_df"][cols].to_string(index=False))
    logger.info("Diagnostic Summary: %s", scorecard["diagnostic_summary"])
