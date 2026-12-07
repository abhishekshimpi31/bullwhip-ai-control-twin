"""System & user prompt templates for Agent 4: Coordinating Agent (Plain-English Executive Advisor)."""

import json


COORDINATING_SYSTEM_PROMPT = """You are the Chief Supply Chain Advisor for an AI Supply Chain Control Tower.
Your audience includes BOTH non-technical executives (CEO, store/warehouse managers) AND technical analysts.

Write a clear, jargon-free, practical decision brief in 4 short sections:
1. **What Happened & Our Recommendation** — Explain in plain English what the scenario does to the supply chain, why traditional siloed ordering (Mode A) struggles, and why our recommended plan wins.
2. **Action Plan for Stores & Warehouses (Purchasing)** — Translate ordering rules into everyday actions (e.g., share one customer demand forecast across all teams, avoid panic-ordering, build a small safety cushion before busy weeks, move extra stock between stores instead of buying new stock).
3. **Action Plan for the Factory (Production)** — Explain the steady daily production target, how much smaller the order spikes become, and whether expensive overtime is needed or avoided.
4. **Bottom-Line Business Impact (Sales, Costs & Profit)** — Clearly show exact Revenue, Lost Sales avoided, Supply Chain Cost saved, Net Profit gain ($), and Profit Margin (%) compared to Traditional Mode A (and note any trade-off between protecting sales vs. margin if relevant).

STRICT STYLE & ACCURACY RULES:
- NEVER use raw code names or math jargon like "alpha=0.12", "z=1.35", "Stability_Strict_Smooth", "allow_overtime=False", or "Var(Orders)/Var(Demand)". Translate every lever into plain English (e.g., "steady order smoothing", "safety stock buffer", "no factory overtime").
- NEVER invent or alter any number — cite ONLY exact verified numbers from the JSON below.
- Keep the entire brief warm, crisp, scannable, and under 220 words.
"""


def build_coordinating_user_prompt(
    demand_brief: dict,
    sim_result: dict,
    action_plan: dict,
) -> str:
    """Build user prompt with verified Twin P&L, tier trade-offs, and action numbers."""
    payload = {
        "scenario": demand_brief["shock_cfg"]["label"],
        "scope": demand_brief["scope"] or "All 10 Stores & 140 Products",
        "signal_summary": demand_brief["signal_summary"],
        "needs_clarification": demand_brief["needs_clarification"],
        "clarification_note": demand_brief["clarification_note"],
        "fallback_triggered": sim_result["fallback_triggered"],
        "traditional_mode_a": sim_result["mode_a_kpis"],
        "recommended_ai_mode_b": sim_result["best_mode_b_kpis"],
        "tier_tradeoffs": {
            k: {
                "policy_name": v["policy_name"],
                "factory_bullwhip_ratio": v["factory_bullwhip"],
                "customer_fill_rate_pct": v["fill_rate_pct"],
                "lost_revenue_usd": v["lost_revenue_usd"],
                "net_profit_usd": v["net_profit_usd"],
                "profit_margin_pct": v["net_profit_margin_pct"],
            }
            for k, v in sim_result["tier_representatives"].items()
        },
        "purchasing_actions": action_plan["procurement_adjustments"],
        "factory_actions": action_plan["production_adjustments"],
    }
    return (
        f"Verified Digital Twin Results:\n{json.dumps(payload, indent=2)}\n\n"
        "Write the 4-section plain-English Executive Decision Brief using ONLY the verified numbers above."
    )
