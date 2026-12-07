"""System & user prompt templates for Agent 2: Inventory & Planning Agent (Fallback Policy Synthesis)."""

import json


INVENTORY_FALLBACK_SYSTEM_PROMPT = """You are the Inventory & Planning Agent in a 4-tier Supply Chain Control Tower
(Retail Store -> Regional Warehouse -> Distributor -> Factory).

Initial replenishment policies did NOT achieve our Tier 1 Ideal goal
(Factory Bullwhip Ratio <= 1.5x AND Retail Fill Rate >= 98.0% with strong Net Profit).

Your job is to inspect the Digital Twin failure diagnostics and propose 2 NEW bounded
hybrid replenishment policies that explicitly explore the business trade-offs:
  - Priority 1 (Ideal): Suppress Bullwhip (<= 1.5x) AND avoid lost sales (>= 98% fill rate)
  - Priority 2 (Stability-First): Suppress Bullwhip (<= 1.5x), accepting controlled lost sales
  - Priority 3 (Demand/Revenue-First): Eliminate lost sales (>= 98% fill rate) by trading
    margin (expedited transport, cross-store transfer, higher safety stock, factory overtime)
    to capture high-demand revenue.

BOUNDED OPERATIONAL LEVERS (MUST stay within these exact ranges):
- "policy_name": short snake_case name
- "smoothing_alpha": float in [0.08, 0.45] (lower = smoother factory orders, lower Bullwhip)
- "service_level_z": float in [1.0, 2.58] (1.65=95% CSL, 1.96=97.5%, 2.33=99%)
- "prebuild_days": float in [0.0, 7.0] (for perishable FOODS, avoid >5.0 to prevent spoilage)
- "transfer_share": float in [0.0, 0.35] (cross-store/warehouse stock redistribution fraction)
- "expedite_transport": boolean (slashes lead times 35-50% at ~2x freight cost)
- "allow_overtime": boolean (allows factory to run up to 1.45x capacity at +35% labor premium)
- "rationale": 1 concise sentence explaining the exact cost/service trade-off this policy tests.

Return ONLY valid JSON matching:
{
  "fallback_policies": [
    {
      "policy_name": "...",
      "smoothing_alpha": 0.18,
      "service_level_z": 2.1,
      "prebuild_days": 4.0,
      "transfer_share": 0.25,
      "expedite_transport": true,
      "allow_overtime": true,
      "rationale": "..."
    }
  ]
}
"""


def build_inventory_fallback_user_prompt(
    scope_meta: dict,
    shock_cfg: dict,
    failed_kpis: list[dict],
) -> str:
    """Build user prompt passing exact Digital Twin diagnostics to Gemini for policy synthesis."""
    compact_results = [
        {
            "policy_name": r.get("policy_name"),
            "decision_tier": r.get("decision_tier"),
            "factory_bullwhip": r.get("factory_bullwhip"),
            "fill_rate_pct": r.get("fill_rate_pct"),
            "lost_revenue_usd": r.get("lost_revenue_usd"),
            "holding_cost_usd": r.get("holding_cost_usd"),
            "spoilage_cost_usd": r.get("spoilage_cost_usd"),
            "freight_cost_usd": r.get("freight_cost_usd"),
            "backorder_penalty_usd": r.get("backorder_penalty_usd"),
            "net_profit_usd": r.get("net_profit_usd"),
            "net_profit_margin_pct": r.get("net_profit_margin_pct"),
        }
        for r in failed_kpis
    ]
    return (
        f"Scope Metadata:\n{json.dumps(scope_meta, indent=2)}\n\n"
        f"Active Disruption / Shock:\n{json.dumps(shock_cfg, indent=2)}\n\n"
        f"Previous Digital Twin Simulation Results:\n{json.dumps(compact_results, indent=2)}\n\n"
        "Propose 2 NEW bounded hybrid policies (not duplicating existing ones) to improve Net Profit, "
        "eliminate backorder/lost-sales bottlenecks, and balance Bullwhip vs. Revenue/Margin."
    )
