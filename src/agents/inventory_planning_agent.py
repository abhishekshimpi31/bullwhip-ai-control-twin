"""Agent 2: Inventory & Planning Agent (Dynamic Policy Designer + LLM Fallback).

Responsibilities:
1. Inspect the ``SharedDemandBrief`` (SKU volatility classes, perishability, active shock)
   and ``supply_chain_config.json`` to dynamically generate tailored replenishment &
   production candidate policies spanning all 3 Executive Priority Tiers.
2. Support Dashboard Mode custom policy sliders seamlessly alongside AI candidates.
3. Provide an LLM-powered (with deterministic backup) fallback refinement hook
   (``propose_fallback_policies``) when initial policies fail to converge or incur
   excessive backorder/lost-sales penalties under severe shocks.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_client import call_gemini_json, traceable_op
from src.digital_twin import load_supply_chain_config
from src.logger import get_logger
from src.prompts.inventory_planning_prompt import (
    INVENTORY_FALLBACK_SYSTEM_PROMPT,
    build_inventory_fallback_user_prompt,
)


logger = get_logger("inventory_planning_agent")


def _sanitize_policy(raw: dict, default_policy: dict, dominant_cat: str) -> dict:
    """Clamp all policy levers to safe operational bounds (prevents invalid LLM outputs)."""
    max_prebuild = 5.0 if dominant_cat == "FOODS" else 7.0
    return {
        "policy_name": str(raw.get("policy_name") or "AI_Hybrid_Policy").strip().replace(" ", "_"),
        "smoothing_alpha": round(max(0.08, min(0.45, float(raw.get("smoothing_alpha", default_policy["smoothing_alpha"])))), 3),
        "service_level_z": round(max(1.0, min(2.58, float(raw.get("service_level_z", default_policy["service_level_z"])))), 3),
        "prebuild_days": round(max(0.0, min(max_prebuild, float(raw.get("prebuild_days", default_policy["prebuild_days"])))), 2),
        "transfer_share": round(max(0.0, min(0.35, float(raw.get("transfer_share", default_policy["transfer_share"])))), 3),
        "transfer_cost_pct_of_price": float(default_policy["transfer_cost_pct_of_price"]),
        "expedite_transport": bool(raw.get("expedite_transport", False)),
        "allow_overtime": bool(raw.get("allow_overtime", True)),
        "order_batching_enabled": False,
        "rationale": str(raw.get("rationale", "Generated policy candidate.")),
    }


@traceable_op(name="Agent 2: Generate Candidate Policies", run_type="chain")
def generate_candidate_policies(
    demand_brief: dict,
    sc_config: dict | None = None,
    custom_policy: dict | None = None,
) -> list[dict]:
    """Dynamically build product- & shock-aware procurement and production policy candidates."""
    sc_config = sc_config or load_supply_chain_config()
    default_pol = sc_config["mode_b_default_policy"]
    scope_meta = demand_brief["scope_meta"]
    shock = demand_brief["shock_cfg"]
    diag = demand_brief["forecast_diagnostics"]
    dominant_cat = scope_meta["dominant_cat"]

    has_delay = bool(shock.get("tier_lead_time_delays"))
    has_surge = float(shock.get("demand_multiplier", 1.0)) > 1.05
    class_counts = diag.get("demand_class_counts", {})
    total_skus = max(1, int(diag.get("sku_count", 1)))
    lumpy_erratic_share = (class_counts.get("Lumpy", 0) + class_counts.get("Erratic", 0)) / total_skus

    raw_candidates = [
        {
            "policy_name": "Stability_Strict_Smooth",
            "smoothing_alpha": 0.12,
            "service_level_z": 1.35,
            "prebuild_days": 1.0,
            "transfer_share": 0.10,
            "expedite_transport": False,
            "allow_overtime": False,
            "rationale": "Tier 2 Stability-First: Maximum order smoothing and zero overtime/expedite to suppress Bullwhip; reveals lost-sales trade-off under surges.",
        },
        {
            "policy_name": "Balanced_AI_Coordinated",
            "smoothing_alpha": 0.20,
            "service_level_z": 1.65,
            "prebuild_days": 2.5,
            "transfer_share": 0.15,
            "expedite_transport": False,
            "allow_overtime": True,
            "rationale": "Tier 1 Balanced baseline: Shared XGBoost forecast + 95% dynamic safety stock + moderate pre-build and cross-store transfer.",
        },
        {
            "policy_name": "PreBuild_And_Transfer",
            "smoothing_alpha": 0.18,
            "service_level_z": 1.96,
            "prebuild_days": 4.0 if dominant_cat == "FOODS" else 5.5,
            "transfer_share": 0.25,
            "expedite_transport": False,
            "allow_overtime": True,
            "rationale": "Tier 1 Surge Shield: Pre-positions stock ahead of event/shock window + 25% cross-store redistribution without paying expedite freight.",
        },
        {
            "policy_name": "Expedite_And_Smooth",
            "smoothing_alpha": 0.18,
            "service_level_z": 1.96,
            "prebuild_days": 3.0,
            "transfer_share": 0.20,
            "expedite_transport": True,
            "allow_overtime": True,
            "rationale": "Disruption Mitigation: Activates expedited freight to cut delayed lead times 35-50% while keeping factory production smooth.",
        },
        {
            "policy_name": "Zero_Lost_Sales_Margin_Tradeoff",
            "smoothing_alpha": 0.28,
            "service_level_z": 2.33,
            "prebuild_days": 4.5 if dominant_cat == "FOODS" else 6.0,
            "transfer_share": 0.30,
            "expedite_transport": True,
            "allow_overtime": True,
            "rationale": "Tier 3 Demand/Revenue-First: 99% CSL safety stock + expedite + transfers + overtime to eliminate lost sales, trading margin % for maximum volume & revenue.",
        },
    ]

    # Dynamic product-driven candidate for Lumpy/Erratic SKU portfolios or combined surge+delay
    if lumpy_erratic_share >= 0.25 or (has_delay and has_surge):
        raw_candidates.append(
            {
                "policy_name": "Crisis_Adaptive_Smooth_Expedite",
                "smoothing_alpha": 0.14,
                "service_level_z": 2.15,
                "prebuild_days": 3.5 if dominant_cat == "FOODS" else 5.0,
                "transfer_share": 0.30,
                "expedite_transport": True,
                "allow_overtime": True,
                "rationale": "Adaptive Crisis Policy: Combines ultra-smooth factory damping (alpha=0.14) with expedited transit and 30% transfers for volatile/disrupted demand.",
            }
        )

    policies = [_sanitize_policy(p, default_pol, dominant_cat) for p in raw_candidates]

    if custom_policy:
        custom_clean = _sanitize_policy(
            {**custom_policy, "policy_name": custom_policy.get("policy_name", "Dashboard_Custom_Policy")},
            default_pol,
            dominant_cat,
        )
        policies.insert(0, custom_clean)

    logger.info(
        "Agent 2 generated %d candidate policies for %s (lumpy_share=%.1f%%, delay=%s, surge=%s)",
        len(policies),
        dominant_cat,
        lumpy_erratic_share * 100.0,
        has_delay,
        has_surge,
    )
    return policies


@traceable_op(name="Agent 2: Fallback Policy Synthesis", run_type="chain")
def propose_fallback_policies(
    demand_brief: dict,
    previous_kpis: list[dict],
    sc_config: dict | None = None,
    use_llm: bool = True,
) -> tuple[list[dict], str]:
    """Synthesize 2 new bounded trade-off policies via Gemini (or deterministic escalation) when Pass 1 struggles."""
    sc_config = sc_config or load_supply_chain_config()
    default_pol = sc_config["mode_b_default_policy"]
    dominant_cat = demand_brief["scope_meta"]["dominant_cat"]

    if use_llm:
        user_prompt = build_inventory_fallback_user_prompt(
            scope_meta=demand_brief["scope_meta"],
            shock_cfg=demand_brief["shock_cfg"],
            failed_kpis=previous_kpis,
        )
        llm_resp = call_gemini_json(INVENTORY_FALLBACK_SYSTEM_PROMPT, user_prompt)
        if llm_resp and isinstance(llm_resp.get("fallback_policies"), list) and llm_resp["fallback_policies"]:
            sanitized = [
                _sanitize_policy(p, default_pol, dominant_cat)
                for p in llm_resp["fallback_policies"][:2]
            ]
            logger.info(
                "Agent 2 LLM fallback proposed %d policies: %s",
                len(sanitized),
                [p["policy_name"] for p in sanitized],
            )
            return sanitized, "gemini_fallback"

    # Deterministic escalation fallback if offline or API unavailable
    escalation = [
        _sanitize_policy(
            {
                "policy_name": "Fallback_Max_Service_Smooth",
                "smoothing_alpha": 0.15,
                "service_level_z": 2.45,
                "prebuild_days": 4.5 if dominant_cat == "FOODS" else 6.5,
                "transfer_share": 0.35,
                "expedite_transport": True,
                "allow_overtime": True,
                "rationale": "Deterministic escalation: 99.3% CSL + max transfer + expedite + tight smoothing to protect revenue.",
            },
            default_pol,
            dominant_cat,
        ),
        _sanitize_policy(
            {
                "policy_name": "Fallback_Margin_Protected_Expedite",
                "smoothing_alpha": 0.12,
                "service_level_z": 1.85,
                "prebuild_days": 2.5,
                "transfer_share": 0.25,
                "expedite_transport": True,
                "allow_overtime": False,
                "rationale": "Deterministic escalation: Expedites transit to clear backorders while disabling factory overtime to protect margin.",
            },
            default_pol,
            dominant_cat,
        ),
    ]
    logger.info("Agent 2 deterministic fallback proposed %d policies.", len(escalation))
    return escalation, "deterministic_fallback"


if __name__ == "__main__":
    from src.agents.demand_signal_agent import run_demand_signal_agent

    brief = run_demand_signal_agent(
        mode="dashboard",
        scope={"dept_id": "FOODS_3"},
        preset_key="combined_crisis",
    )
    candidates = generate_candidate_policies(brief)
    logger.info("Candidate policy names: %s", [c["policy_name"] for c in candidates])

    # Smoke-test LLM fallback refinement on simulated combined_crisis bottleneck diagnostics
    sample_failed = [
        {
            "policy_name": "Balanced_AI_Coordinated",
            "decision_tier": "Tier 1 — Ideal Win",
            "factory_bullwhip": 0.69,
            "fill_rate_pct": 100.0,
            "lost_revenue_usd": 0.0,
            "holding_cost_usd": 119.84,
            "spoilage_cost_usd": 0.0,
            "freight_cost_usd": 3698.51,
            "backorder_penalty_usd": 12944.50,
            "net_profit_usd": -6057.12,
            "net_profit_margin_pct": -16.37,
        }
    ]
    fb_policies, fb_src = propose_fallback_policies(brief, sample_failed, use_llm=True)
    logger.info("Fallback source=%s | policies=%s", fb_src, fb_policies)
