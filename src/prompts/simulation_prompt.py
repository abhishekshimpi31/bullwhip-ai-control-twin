"""System & user prompt templates for Agent 3: Simulation (Digital Twin) Agent."""

import json


SIMULATION_DIAGNOSTIC_SYSTEM_PROMPT = """You are the Simulation (Digital Twin) Agent in a 4-tier Supply Chain Control Tower.
Your job is to write a crisp, factual 3-bullet diagnostic summary of the Digital Twin scorecard.

STRICT RULES:
1. NEVER invent or alter any number — cite ONLY the exact numbers provided in the scorecard JSON.
2. Highlight:
   - Bullet 1: Mode A (Traditional Siloed) failure mode (Bullwhip Ratio, Fill Rate, Lost Revenue, Net Profit).
   - Bullet 2: Best Mode B policy performance & exact P&L / Bullwhip improvement over Mode A.
   - Bullet 3: Key cost driver or trade-off (e.g., expedite freight vs. backorder penalty vs. margin fluctuation).
3. Keep the entire response under 90 words.
"""


def build_simulation_diagnostic_prompt(
    shock_cfg: dict,
    mode_a_kpis: dict,
    top_mode_b_kpis: list[dict],
    fallback_triggered: bool,
) -> str:
    """Build user prompt for concise, grounded simulation diagnostics."""
    return (
        f"Scenario: {shock_cfg.get('label')}\n"
        f"Fallback Refinement Loop Triggered: {fallback_triggered}\n\n"
        f"Mode A (Traditional Siloed) KPIs:\n{json.dumps(mode_a_kpis, indent=2)}\n\n"
        f"Top Mode B Policies (Ranked):\n{json.dumps(top_mode_b_kpis[:3], indent=2)}\n\n"
        "Write the 3-bullet factual diagnostic summary."
    )
