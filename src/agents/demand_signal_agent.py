"""Agent 1: Demand & Signal Agent (Dual-Mode: Dashboard Structured OR LLM Chatbot).

Responsibilities:
1. Accept EITHER:
   - Dashboard Mode: explicit ``scope`` + ``shock_cfg`` (or ``preset_key``) selected by user
   - Chatbot Mode: free-text ``user_query`` parsed via Google AI Studio (Gemini) into the
     exact same validated schema (with safe deterministic regex fallback if offline)
2. Never hallucinate unstated disruption durations: flags ``needs_clarification`` and
   supplies bounded sensitivity ranges when text is vague (e.g., "heavy snow").
3. Load the 56-day M5 XGBoost forecast + POS feed and SKU risk profile, summarize
   upcoming ``event_in_10_days`` / ``snap_active`` / ``Lumpy`` SKU risk, and broadcast
   ONE unified ``SharedDemandBrief`` to all 4 tiers and Agent 2.
"""

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

import config
from src.agents.guardrails import validate_user_input
from src.agents.llm_client import call_llm_json, traceable_op
from src.demand_forecasting.model_training.drift_monitor import scan_forecast_surges
from src.digital_twin import (
    load_supply_chain_config,
    load_twin_inputs,
    prepare_scope_demand_series,
)
from src.logger import get_logger
from src.prompts.demand_signal_prompt import (
    DEMAND_SIGNAL_SYSTEM_PROMPT,
    build_demand_signal_user_prompt,
)


logger = get_logger("demand_signal_agent")

VALID_CATS = {"FOODS", "HOUSEHOLD", "HOBBIES"}
VALID_DEPTS = {"FOODS_1", "FOODS_2", "FOODS_3", "HOUSEHOLD_1", "HOUSEHOLD_2", "HOBBIES_1", "HOBBIES_2"}
VALID_STATES = {"CA", "TX", "WI"}
VALID_STORES = {"CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"}
VALID_TIERS = {"retail_store", "regional_warehouse", "distributor", "factory"}


def _validate_requested_entities(
    requested: dict | None,
    scope: dict,
    feed_df: pd.DataFrame,
    lang: str = "en",
) -> tuple[bool, str]:
    """Verify every requested store, state, category, department, and article exists in feed_df."""
    req = requested or {}
    valid_sets = {
        "cat_id": set(feed_df["cat_id"].unique()),
        "dept_id": set(feed_df["dept_id"].unique()),
        "state_id": set(feed_df["state_id"].unique()),
        "store_id": set(feed_df["store_id"].unique()),
        "item_id": set(feed_df["item_id"].unique()),
    }
    labels_en = {
        "cat_id": "category",
        "dept_id": "department",
        "state_id": "state",
        "store_id": "store",
        "item_id": "article",
    }

    missing_msgs = []
    for key in ["state_id", "store_id", "cat_id", "dept_id", "item_id"]:
        raw_val = req.get(key)
        scoped_val = scope.get(key)
        check_val = scoped_val or raw_val
        if check_val is None or str(check_val).strip() == "":
            continue
        check_str = str(check_val).strip()
        # Accept exact match (or uppercase match for M5 codes)
        if check_str in valid_sets[key] or check_str.upper() in valid_sets[key]:
            scope[key] = check_str if check_str in valid_sets[key] else check_str.upper()
        else:
            missing_msgs.append(f"{labels_en[key]} '{check_str}'")

    if missing_msgs:
        sample_items = ", ".join(sorted(valid_sets["item_id"])[:5])
        if lang == "de":
            msg = (
                f"Nicht im Datensatz gefunden: {', '.join(missing_msgs)}. "
                f"Unser Kaggle-M5-Datensatz enthält kodierte Artikel-IDs (z. B. {sample_items}), "
                f"Bundesstaaten (CA, TX, WI), Filialen (CA_1–CA_4, TX_1–TX_3, WI_1–WI_3) "
                f"und Abteilungen (FOODS_1–3, HOUSEHOLD_1–2, HOBBIES_1–2)."
            )
        else:
            msg = (
                f"Not found in our dataset: {', '.join(missing_msgs)}. "
                f"Our Kaggle M5 dataset uses coded article IDs (140 SKUs, e.g., {sample_items}), "
                f"States (CA, TX, WI), Stores (CA_1–CA_4, TX_1–TX_3, WI_1–WI_3), "
                f"and Departments (FOODS_1–3, HOUSEHOLD_1–2, HOBBIES_1–2)."
            )
        return False, msg

    return True, ""


def _sanitize_scope(raw_scope: dict | None) -> dict:
    """Keep only valid M5 hierarchy scope keys and values."""
    raw = raw_scope or {}
    clean = {}
    if raw.get("cat_id") in VALID_CATS:
        clean["cat_id"] = raw["cat_id"]
    if raw.get("dept_id") in VALID_DEPTS:
        clean["dept_id"] = raw["dept_id"]
    if raw.get("state_id") in VALID_STATES:
        clean["state_id"] = raw["state_id"]
    if raw.get("store_id") in VALID_STORES:
        clean["store_id"] = raw["store_id"]
    if raw.get("item_id"):
        clean["item_id"] = str(raw["item_id"]).strip()
    return clean


def _sanitize_shock_cfg(raw_shock: dict | None) -> dict:
    """Validate and bound shock parameters so Digital Twin always receives clean numbers."""
    raw = raw_shock or {}
    raw_delays = raw.get("tier_lead_time_delays") or {}
    clean_delays = {
        k: max(0, min(30, int(v)))
        for k, v in raw_delays.items()
        if k in VALID_TIERS and v is not None and int(v) > 0
    }
    return {
        "label": str(raw.get("label") or "Custom Scenario"),
        "demand_multiplier": round(max(0.2, min(3.0, float(raw.get("demand_multiplier", 1.0)))), 3),
        "shock_start_day": max(1, min(50, int(raw.get("shock_start_day", config.DEFAULT_SHOCK_START_DAY)))),
        "shock_duration_days": max(0, min(42, int(raw.get("shock_duration_days", 0)))),
        "tier_lead_time_delays": clean_delays,
        "transport_capacity_ratio": round(max(0.2, min(1.0, float(raw.get("transport_capacity_ratio", 1.0)))), 3),
        "freight_cost_multiplier": round(max(1.0, min(4.0, float(raw.get("freight_cost_multiplier", 1.0)))), 3),
        "tariff_cogs_increase_pct": round(max(0.0, min(0.5, float(raw.get("tariff_cogs_increase_pct", 0.0)))), 4),
    }


def _deterministic_parse_query(user_query: str) -> dict:
    """Lightweight regex fallback parser when Gemini API is unavailable."""
    q_upper = user_query.upper()
    q_lower = user_query.lower()

    scope = {}
    requested_entities = {}
    item_match = re.search(r"\b((?:FOODS|HOUSEHOLD|HOBBIES)_[123]_\d{3})\b", q_upper)
    if item_match:
        scope["item_id"] = item_match.group(1)
    else:
        art_req = re.search(
            r"\b(?:article|item|sku|product|artikel)\s+(?:name|named|called|id)?\s*[:=]?\s*['\"]?([a-zA-Z0-9_\-]+)['\"]?",
            user_query,
            flags=re.IGNORECASE,
        )
        if art_req and art_req.group(1).lower() not in {"for", "in", "of", "the", "all", "is", "are"}:
            requested_entities["item_id"] = art_req.group(1)
    for s in VALID_STORES:
        if s in q_upper:
            scope["store_id"] = s
            break
    if "store_id" not in scope:
        st_req = re.search(r"\b(?:store|filiale)\s+([A-Z]{2}_\d+)\b", q_upper)
        if st_req:
            requested_entities["store_id"] = st_req.group(1)
    for d in VALID_DEPTS:
        if d in q_upper:
            scope["dept_id"] = d
            break
    if "dept_id" not in scope:
        for c in VALID_CATS:
            if c in q_upper:
                scope["cat_id"] = c
                break
    if "store_id" not in scope:
        if "california" in q_lower or re.search(r"\bCA\b", q_upper):
            scope["state_id"] = "CA"
        elif "texas" in q_lower or re.search(r"\bTX\b", q_upper):
            scope["state_id"] = "TX"
        elif "wisconsin" in q_lower or re.search(r"\bWI\b", q_upper):
            scope["state_id"] = "WI"

    # Extract explicit demand % change
    demand_mult = 1.0
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", q_lower)
    if pct_match and any(w in q_lower for w in ["demand", "sales", "increase", "jump", "surge", "spike", "drop"]):
        pct = float(pct_match.group(1))
        demand_mult = round(1.0 - pct / 100.0, 3) if "drop" in q_lower else round(1.0 + pct / 100.0, 3)

    # Extract explicit delay days / weeks
    delays = {}
    delay_days = 0
    delay_match = re.search(r"(\d+)\s*[- ]*(day|week)s?\s*(?:delivery\s*)?delay", q_lower)
    if not delay_match:
        delay_match = re.search(r"delay(?:ed)?\s*(?:by\s*)?(\d+)\s*[- ]*(day|week)s?", q_lower)
    if delay_match:
        val = int(delay_match.group(1))
        delay_days = val * 7 if delay_match.group(2) == "week" else val
        if "warehouse" in q_lower or "store" in q_lower or "snow" in q_lower or "weather" in q_lower:
            delays["retail_store"] = delay_days
        else:
            delays["factory"] = delay_days

    # Extract explicit duration
    duration_days = 0
    dur_match = re.search(r"(?:for|next|over)\s*(?:the\s*)?(?:next\s*)?(\d+)\s*(day|week)s?", q_lower)
    if dur_match:
        val = int(dur_match.group(1))
        duration_days = val * 7 if dur_match.group(2) == "week" else val
    elif demand_mult != 1.0 or delay_days > 0:
        duration_days = 14

    vague_weather = any(w in q_lower for w in ["snow", "storm", "strike", "flood", "hurricane"]) and delay_days == 0
    return {
        "scope": scope,
        "requested_entities": requested_entities,
        "shock_cfg": {
            "label": "Parsed Query Scenario",
            "demand_multiplier": demand_mult,
            "shock_start_day": config.DEFAULT_SHOCK_START_DAY,
            "shock_duration_days": duration_days,
            "tier_lead_time_delays": delays,
            "transport_capacity_ratio": 0.85 if delays else 1.0,
            "freight_cost_multiplier": 1.2 if delays else 1.0,
            "tariff_cogs_increase_pct": 0.0,
        },
        "is_temporary_shock": duration_days > 0,
        "needs_clarification": vague_weather,
        "sensitivity_delay_range": [3, 5, 7] if vague_weather else [],
        "clarification_note": (
            "Disruption mentioned without explicit delay duration; recommend sweeping [3, 5, 7] delay days."
            if vague_weather
            else ""
        ),
        "signal_summary": f"Deterministic parser extracted demand_mult={demand_mult}, duration={duration_days}d, delays={delays}.",
    }


@traceable_op(name="Agent 1: Demand & Signal", run_type="chain")
def run_demand_signal_agent(
    mode: str = "dashboard",
    scope: dict | None = None,
    preset_key: str | None = None,
    shock_cfg: dict | None = None,
    user_query: str | None = None,
    feed_df: pd.DataFrame | None = None,
    risk_df: pd.DataFrame | None = None,
    sc_config: dict | None = None,
    llm_model: str | None = None,
    response_language: str = "en",
    horizon_days: int = 56,
) -> dict:
    """Execute Agent 1 in either 'dashboard' (structured) or 'chatbot' (multilingual EN/DE) mode."""
    sc_config = sc_config or load_supply_chain_config()
    if feed_df is None or risk_df is None:
        feed_df, risk_df = load_twin_inputs()

    parser_source = "dashboard_structured"
    needs_clarification = False
    sensitivity_range: list[int] = []
    clarification_note = ""
    signal_summary = ""
    detected_lang = response_language if response_language in {"en", "de"} else "en"

    if mode == "chatbot" and user_query:
        logger.info("Agent 1 running in CHATBOT mode on query: %s", user_query)
        guard = validate_user_input(user_query)
        if not guard["allowed"]:
            return {
                "agent": "Demand & Signal Agent",
                "input_mode": mode,
                "parser_source": "guardrail_blocked",
                "guardrail_blocked": True,
                "guardrail_category": guard["category"],
                "guardrail_reason": guard["reason"],
                "response_language": detected_lang,
            }
        user_query = guard["sanitized_query"]
        presets = list(sc_config["external_shock_presets"].keys())
        user_prompt = build_demand_signal_user_prompt(
            user_query=user_query,
            default_start_day=config.DEFAULT_SHOCK_START_DAY,
            available_presets=presets,
        )
        parser_model = (
            "gpt-4.1-mini"
            if (llm_model and llm_model.startswith("gpt-"))
            else (llm_model or getattr(config, "DEFAULT_PARSER_MODEL", "gpt-4.1-mini"))
        )
        llm_parsed, used_model = call_llm_json(
            DEMAND_SIGNAL_SYSTEM_PROMPT,
            user_prompt,
            temperature=0.0,
            model_override=parser_model,
        )
        if llm_parsed is not None:
            parsed = llm_parsed
            parser_source = f"llm ({used_model})"
        else:
            parsed = _deterministic_parse_query(user_query)
            parser_source = "deterministic_regex_fallback"

        final_scope = _sanitize_scope(parsed.get("scope"))
        final_shock = _sanitize_shock_cfg(parsed.get("shock_cfg"))
        needs_clarification = bool(parsed.get("needs_clarification", False))
        sensitivity_range = [int(x) for x in parsed.get("sensitivity_delay_range", []) if isinstance(x, (int, float))]
        clarification_note = str(parsed.get("clarification_note", ""))
        signal_summary = str(parsed.get("signal_summary", ""))
        if parsed.get("response_language") in {"en", "de"}:
            detected_lang = parsed["response_language"]
        elif any(w in user_query.lower() for w in ["nachfrage", "werk", "liefer", "schnee", "filiale", "artikel", "was passiert"]):
            detected_lang = "de"

        # Strict entity existence validation (prevents silent fallback to ALL_NETWORK!)
        ent_ok, ent_msg = _validate_requested_entities(
            parsed.get("requested_entities"),
            final_scope,
            feed_df,
            lang=detected_lang,
        )
        if not ent_ok:
            logger.warning("Agent 1 entity validation failed: %s", ent_msg)
            return {
                "agent": "Demand & Signal Agent",
                "input_mode": mode,
                "parser_source": parser_source,
                "guardrail_blocked": False,
                "entity_not_found": True,
                "entity_error_message": ent_msg,
                "response_language": detected_lang,
                "scope": final_scope,
            }
    else:
        logger.info("Agent 1 running in DASHBOARD mode (scope=%s, preset=%s)", scope, preset_key)
        final_scope = _sanitize_scope(scope)
        if shock_cfg is not None:
            final_shock = _sanitize_shock_cfg(shock_cfg)
        elif preset_key and preset_key in sc_config["external_shock_presets"]:
            final_shock = _sanitize_shock_cfg(sc_config["external_shock_presets"][preset_key])
        else:
            final_shock = _sanitize_shock_cfg(sc_config["external_shock_presets"]["organic_baseline"])
        signal_summary = f"Dashboard scenario '{final_shock['label']}' configured for scope={final_scope or 'ALL_NETWORK'}."

    daily_df, scope_meta = prepare_scope_demand_series(
        feed_df, risk_df, scope=final_scope, horizon_days=horizon_days
    )
    surge_scan_df = scan_forecast_surges(feed_df, risk_df, scope=final_scope)
    surging_count = int((surge_scan_df["forecast_signal"] == "Demand Surge").sum()) if not surge_scan_df.empty else 0

    # Summarize SKU risk & event/SNAP exposure within scope
    sub_risk = risk_df.copy()
    for col, val in final_scope.items():
        if col in sub_risk.columns:
            sub_risk = sub_risk[sub_risk[col] == val]

    demand_class_counts = (
        sub_risk["demand_class"].value_counts().to_dict()
        if "demand_class" in sub_risk.columns and not sub_risk.empty
        else {}
    )
    avg_val_bias = round(float(sub_risk["val_bias_pct"].mean()), 2) if not sub_risk.empty else 0.0
    event_window_days = int(daily_df["event_in_10_days"].sum())
    snap_days = int(daily_df["snap_active"].sum())

    brief = {
        "agent": "Demand & Signal Agent",
        "input_mode": mode,
        "parser_source": parser_source,
        "guardrail_blocked": False,
        "entity_not_found": False,
        "response_language": detected_lang,
        "scope": final_scope,
        "scope_meta": scope_meta,
        "shock_cfg": final_shock,
        "needs_clarification": needs_clarification,
        "sensitivity_delay_range": sensitivity_range,
        "clarification_note": clarification_note,
        "signal_summary": signal_summary,
        "forecast_diagnostics": {
            "sku_count": int(len(sub_risk)),
            "demand_class_counts": demand_class_counts,
            "avg_val_bias_pct": avg_val_bias,
            "event_lookahead_days_in_horizon": event_window_days,
            "snap_days_in_horizon": snap_days,
            "surging_articles_count": surging_count,
        },
        "surge_scan_df": surge_scan_df,
        "daily_demand_df": daily_df,
    }
    logger.info(
        "Agent 1 brief ready | source=%s | scope=%s | mult=%.2fx | delays=%s | SKUs=%d",
        parser_source,
        final_scope or "ALL_NETWORK",
        final_shock["demand_multiplier"],
        final_shock["tier_lead_time_delays"],
        len(sub_risk),
    )
    return brief


if __name__ == "__main__":
    # Smoke-test BOTH Dashboard Mode and Chatbot Mode
    dash_brief = run_demand_signal_agent(
        mode="dashboard",
        scope={"dept_id": "FOODS_3"},
        preset_key="combined_crisis",
    )
    logger.info("Dashboard Mode Summary: %s", dash_brief["signal_summary"])

    chat_brief = run_demand_signal_agent(
        mode="chatbot",
        user_query="What if demand for FOODS_3 in CA_3 jumps 30% for the next 14 days while our factory has a 10 day delivery delay?",
    )
    logger.info(
        "Chatbot Mode Result -> source=%s | scope=%s | shock=%s | summary=%s",
        chat_brief["parser_source"],
        chat_brief["scope"],
        chat_brief["shock_cfg"],
        chat_brief["signal_summary"],
    )
