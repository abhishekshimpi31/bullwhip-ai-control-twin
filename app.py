"""Phase 3: Bullwhip AI Control Twin — Interactive Streamlit Dashboard.

Dual-mode executive & operational interface connecting:
- Phase 1: Kaggle M5 Demand Forecasting (CUDA XGB_Lean_Model, Weekly WMAPE & Bias)
- Phase 2: 4-Tier Asymmetric Beer Game Digital Twin + 4 Collaborating AI Agents
  (Demand & Signal, Inventory & Planning, Simulation, Coordinating)

Supports BOTH:
1. Dashboard Controls (structured scope, disruption presets/sliders, custom policy)
2. AI Control Tower Chatbot (natural-language queries via Google AI Studio Gemini
   with anti-hallucination sensitivity sweeps and graceful deterministic fallback)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.agents.coordinating_agent import run_coordinating_agent, run_surging_articles_batch
from src.agents.demand_signal_agent import run_demand_signal_agent
from src.agents.inventory_planning_agent import generate_candidate_policies
from src.agents.llm_client import get_provider_status, is_llm_available
from src.agents.simulation_agent import run_simulation_agent
from src.demand_forecasting.model_training.drift_monitor import (
    compute_article_reality_scorecard,
    compute_feature_drift_summary,
    compute_weekly_accuracy_and_drift,
    filter_feed_by_scope,
)
from src.digital_twin import TIER_ORDER, load_supply_chain_config, load_twin_inputs
from src.logger import get_logger


logger = get_logger("app")

st.set_page_config(
    page_title="Bullwhip AI Control Twin",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=3600)
def get_cached_twin_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load 56-day demand feed, 140-SKU risk profile, and supply_chain_config.json once."""
    feed_df, risk_df = load_twin_inputs()
    sc_config = load_supply_chain_config()
    return feed_df, risk_df, sc_config


@st.cache_data(ttl=3600)
def get_cached_phase1_tables() -> dict[str, pd.DataFrame]:
    """Load Phase 1 headline evaluation CSVs for the Forecasting & SKU Risk tab."""
    files = {
        "overall": config.EDA_CSV_DIR / "model_test_headline_overall.csv",
        "by_cat": config.EDA_CSV_DIR / "model_test_headline_by_cat.csv",
        "by_dept": config.EDA_CSV_DIR / "model_test_headline_by_dept.csv",
        "daily_test": config.EDA_CSV_DIR / "model_test_daily_actual_vs_forecast.csv",
    }
    tables = {}
    for key, path in files.items():
        if path.exists():
            tables[key] = pd.read_csv(path)
    return tables


def _build_bullwhip_wave_chart(trace_a: pd.DataFrame, trace_b: pd.DataFrame, best_name: str) -> go.Figure:
    """Plot POS Demand vs. Mode A Factory panic swings vs. Mode B smoothed production."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trace_a["date"],
            y=trace_a["pos_demand"],
            name="End-Customer POS Demand",
            line=dict(color="#1f77b4", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trace_a["date"],
            y=trace_a["factory_order"],
            name="Mode A: Traditional Siloed Factory Orders",
            line=dict(color="#d62728", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trace_b["date"],
            y=trace_b["factory_order"],
            name=f"Mode B ({best_name}): AI-Coordinated Factory Orders",
            line=dict(color="#2ca02c", width=3),
        )
    )
    fig.update_layout(
        title=f"Bullwhip Effect Wave — POS Demand vs. Factory Orders ({len(trace_a)}-Day Beer Game Horizon)",
        xaxis_title="Date",
        yaxis_title="Daily Units",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=55, b=75),
    )
    return fig


def _build_bullwhip_ladder_chart(mode_a_kpis: dict, mode_b_kpis: dict) -> go.Figure:
    """Bar chart comparing Bullwhip Ratio across all 4 tiers (Mode A vs. Mode B)."""
    tiers = ["Retail Store", "Regional Warehouse", "Distributor", "Factory"]
    a_vals = [
        mode_a_kpis["retail_bullwhip"],
        mode_a_kpis["warehouse_bullwhip"],
        mode_a_kpis["distributor_bullwhip"],
        mode_a_kpis["factory_bullwhip"],
    ]
    b_vals = [
        mode_b_kpis["retail_bullwhip"],
        mode_b_kpis["warehouse_bullwhip"],
        mode_b_kpis["distributor_bullwhip"],
        mode_b_kpis["factory_bullwhip"],
    ]
    fig = go.Figure(
        data=[
            go.Bar(name="Mode A (Traditional Siloed)", x=tiers, y=a_vals, marker_color="#d62728"),
            go.Bar(name="Mode B (AI-Coordinated)", x=tiers, y=b_vals, marker_color="#2ca02c"),
        ]
    )
    fig.add_hline(y=1.5, line_dash="dash", line_color="#ff7f0e", annotation_text="Tier 1 Target (1.5x)")
    fig.update_layout(
        title="4-Tier Bullwhip Amplification Ladder (Var(Orders) / Var(POS Demand))",
        yaxis_title="Bullwhip Ratio (x)",
        barmode="group",
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=55, b=75),
    )
    return fig


def _build_cost_breakdown_chart(mode_a_kpis: dict, mode_b_kpis: dict) -> go.Figure:
    """Grouped bar chart comparing supply-chain cost components & lost revenue."""
    components = [
        ("Lost Revenue", "lost_revenue_usd"),
        ("Holding Cost", "holding_cost_usd"),
        ("Spoilage", "spoilage_cost_usd"),
        ("Freight / Expedite", "freight_cost_usd"),
        ("Transfers", "transfer_cost_usd"),
        ("Factory Overtime", "overtime_cost_usd"),
        ("Backorder Penalty", "backorder_penalty_usd"),
    ]
    labels = [c[0] for c in components]
    a_vals = [mode_a_kpis.get(c[1], 0.0) for c in components]
    b_vals = [mode_b_kpis.get(c[1], 0.0) for c in components]
    fig = go.Figure(
        data=[
            go.Bar(name="Mode A (Traditional Siloed)", x=labels, y=a_vals, marker_color="#d62728"),
            go.Bar(name="Mode B (AI-Coordinated)", x=labels, y=b_vals, marker_color="#2ca02c"),
        ]
    )
    fig.update_layout(
        title="Supply Chain Cost & Lost Revenue Breakdown ($)",
        yaxis_title="USD ($)",
        barmode="group",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=55, b=80),
    )
    return fig


def _build_tier_deep_dive_chart(trace_a: pd.DataFrame, trace_b: pd.DataFrame, tier_key: str, tier_label: str) -> go.Figure:
    """Compare Mode A vs. Mode B inventory and order trajectories for a selected tier."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=trace_a["date"], y=trace_a[f"{tier_key}_inv"], name="Mode A Inventory", line=dict(color="#d62728", dash="dash"))
    )
    fig.add_trace(
        go.Scatter(x=trace_b["date"], y=trace_b[f"{tier_key}_inv"], name="Mode B Inventory", line=dict(color="#2ca02c", width=2.5))
    )
    fig.add_trace(
        go.Scatter(x=trace_a["date"], y=trace_a[f"{tier_key}_order"], name="Mode A Orders", line=dict(color="#ff7f0e", width=1.5))
    )
    fig.add_trace(
        go.Scatter(x=trace_b["date"], y=trace_b[f"{tier_key}_order"], name="Mode B Orders", line=dict(color="#1f77b4", width=2))
    )
    fig.update_layout(
        title=f"{tier_label} — Daily Inventory & Order Trajectory (Mode A vs. Mode B)",
        xaxis_title="Date",
        yaxis_title="Units",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=55, b=75),
    )
    return fig


# === Initialize Cached Data & Session State ===
feed_df, risk_df, sc_config = get_cached_twin_data()
phase1_tables = get_cached_phase1_tables()
llm_ready = is_llm_available()

if "ct_result" not in st.session_state:
    st.session_state["ct_result"] = None
if "app_chat_history" not in st.session_state:
    st.session_state["app_chat_history"] = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm your **Bullwhip AI Copilot** (English & Deutsch). "
                "Ask about any store, department, or article—I'll run the 4 agents and update the live dashboard automatically!"
            ),
        }
    ]

# Pin the AI Copilot popover button as a floating bottom-right bubble
st.html(
    """
    <style>
    .st-key-app_copilot_bubble {
        position: fixed !important;
        bottom: 24px !important;
        right: 24px !important;
        z-index: 9999 !important;
        width: auto !important;
    }
    .st-key-app_copilot_bubble button {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.72rem 1.25rem !important;
        box-shadow: 0 10px 25px rgba(37, 99, 235, 0.35) !important;
        font-weight: 600 !important;
    }
    .st-key-app_copilot_bubble button:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 30px rgba(37, 99, 235, 0.45) !important;
    }
    </style>
    """
)

# === Header & Top-Level Page Navigation ===
st.title(":material/hub: Bullwhip AI Control Twin")
st.caption(
    "Demand Forecasting (Kaggle M5 + XGBoost) · 4-Tier Beer Game Digital Twin · "
    "Autonomous Multi-Agent Supply Chain Control Tower"
)

active_page = st.segmented_control(
    "Workspace page",
    options=["AI Control Tower", "Forecast Reality & Model Health"],
    default="AI Control Tower",
    label_visibility="collapsed",
)

# === Sidebar Configuration (Always Visible & Interactive) ===
with st.sidebar:
    st.header(":material/tune: Scenario & network controls")
    providers = get_provider_status()
    model_options = getattr(
        config,
        "LLM_MODEL_OPTIONS",
        {
            "gpt-4.1": "OpenAI · gpt-4.1 (Recommended — Best EN/DE)",
            "gpt-4.1-mini": "OpenAI · gpt-4.1-mini (Fast & Low Cost)",
            "gpt-4o": "OpenAI · gpt-4o",
            "gemini-3.5-flash": "Google · gemini-3.5-flash (Backup)",
            "offline": "Offline · Deterministic Only (No API)",
        },
    )
    model_keys = list(model_options.keys())
    default_model_idx = 0 if providers.get("openai") else (model_keys.index("gemini-3.5-flash") if providers.get("gemini") and "gemini-3.5-flash" in model_keys else len(model_keys) - 1)
    selected_llm_model = st.selectbox(
        "AI Advisor model",
        options=model_keys,
        index=default_model_idx,
        format_func=lambda k: model_options[k],
        help="Switch AI models live during your demo! OpenAI gpt-4.1 is recommended for crisp English & German executive briefs; Google Gemini and Offline mode act as instant backups.",
    )
    use_llm = selected_llm_model != "offline"

    status_bits = []
    if providers.get("openai"):
        status_bits.append("OpenAI")
    if providers.get("gemini"):
        status_bits.append("Gemini")
    if providers.get("langsmith"):
        status_bits.append("LangSmith Tracing")
    if status_bits:
        st.success(" · ".join(status_bits) + " Active", icon=":material/check_circle:")
    else:
        st.info("Offline deterministic mode (add OPENAI_API_KEY or GEMINI_API_KEY in .env).", icon=":material/info:")

    st.divider()
    st.subheader("1. Supply chain scope")
    cat_opt = st.selectbox(
        "Category",
        ["ALL", "FOODS", "HOUSEHOLD", "HOBBIES"],
        index=1,
        help="Filter by M5 product category. FOODS is perishable (excess stock spoils faster); HOUSEHOLD & HOBBIES are durable.",
    )
    dept_choices = ["ALL"] + sorted(
        feed_df["dept_id"].unique().tolist()
        if cat_opt == "ALL"
        else feed_df.loc[feed_df["cat_id"] == cat_opt, "dept_id"].unique().tolist()
    )
    dept_default = dept_choices.index("FOODS_3") if "FOODS_3" in dept_choices else 0
    dept_opt = st.selectbox(
        "Department",
        dept_choices,
        index=dept_default,
        help="Drill into a specific M5 department (20 stratified SKUs each) or select ALL to simulate the entire category.",
    )

    state_opt = st.selectbox(
        "State",
        ["ALL", "CA", "TX", "WI"],
        index=0,
        help="Filter by US state (California, Texas, or Wisconsin) to test regional weather or freight shocks.",
    )
    store_choices = ["ALL"] + sorted(
        feed_df["store_id"].unique().tolist()
        if state_opt == "ALL"
        else feed_df.loc[feed_df["state_id"] == state_opt, "store_id"].unique().tolist()
    )
    store_opt = st.selectbox(
        "Store",
        store_choices,
        index=0,
        help="Inspect a single store (e.g. CA_3, highest revenue) or ALL stores combined.",
    )

    art_pool = feed_df
    if cat_opt != "ALL":
        art_pool = art_pool[art_pool["cat_id"] == cat_opt]
    if dept_opt != "ALL":
        art_pool = art_pool[art_pool["dept_id"] == dept_opt]
    article_choices = ["ALL"] + sorted(art_pool["item_id"].unique().tolist())
    article_opt = st.selectbox(
        "Article (SKU)",
        article_choices,
        index=0,
        help="Select ALL to scan every article in the store/department automatically, or pick ONE specific article to analyze in isolation.",
    )

    selected_scope = {}
    if cat_opt != "ALL":
        selected_scope["cat_id"] = cat_opt
    if dept_opt != "ALL":
        selected_scope["dept_id"] = dept_opt
    if state_opt != "ALL":
        selected_scope["state_id"] = state_opt
    if store_opt != "ALL":
        selected_scope["store_id"] = store_opt
    if article_opt != "ALL":
        selected_scope["item_id"] = article_opt

    st.divider()
    st.subheader("2. External disruption scenario")
    sim_horizon_days = st.slider(
        "Simulation horizon (days)",
        min_value=28,
        max_value=56,
        value=56,
        step=7,
        help="Length of the 4-Tier Beer Game Digital Twin simulation (default 56 days = 8 weeks). Longer horizons let you see the full upstream Bullwhip wave and post-shock recovery.",
    )
    presets = sc_config["external_shock_presets"]
    preset_keys = list(presets.keys())
    preset_labels = {k: presets[k]["label"] for k in preset_keys}
    selected_preset = st.selectbox(
        "Disruption preset",
        options=preset_keys,
        index=preset_keys.index("combined_crisis"),
        format_func=lambda k: preset_labels[k],
        help="Pre-configured real-world disruptions (demand surge, weather delay, freight shortage, trade tariff, or combined crisis).",
    )

    customize_shock = st.toggle(
        "Customize disruption sliders",
        value=False,
        help="Turn ON to manually adjust demand surge %, lead-time delays, truck capacity, and tariff rates.",
    )
    base_shock = presets[selected_preset]
    custom_shock_cfg = None
    if customize_shock:
        d_mult = st.slider(
            "Demand multiplier",
            0.70,
            2.00,
            float(base_shock["demand_multiplier"]),
            0.05,
            help="Multiplies daily customer demand during the shock window (e.g. 1.30 = +30% surge). Higher -> greater stockout risk & stronger Mode A Bullwhip spike; Lower -> excess inventory risk.",
        )
        s_start = st.slider(
            "Shock start day (1–56)",
            5,
            40,
            int(base_shock["shock_start_day"]),
            1,
            help="Which day of the 56-day simulation the disruption begins (Days 1–14 are normally steady-state warm-up).",
        )
        s_dur = st.slider(
            "Shock duration (days)",
            0,
            35,
            int(base_shock["shock_duration_days"]),
            1,
            help="How many consecutive days the demand surge or delay lasts. Longer duration -> deeper inventory drain and stronger Bullwhip recovery wave.",
        )
        ret_delay = st.slider(
            "Last-mile delay: Warehouse → Store (days)",
            0,
            10,
            int(base_shock["tier_lead_time_delays"].get("retail_store", 0)),
            1,
            help="Extra transit days from Regional Warehouse to Retail Store (e.g. snowstorm/road closure). Higher -> immediate store shelf stockouts & lost sales.",
        )
        dist_delay = st.slider(
            "Mid-mile delay: Factory → Distributor (days)",
            0,
            15,
            int(base_shock["tier_lead_time_delays"].get("distributor", 0)),
            1,
            help="Extra shipping days between Factory and Distributor (e.g. port congestion). Higher -> upstream backorders & stronger Bullwhip amplification.",
        )
        fac_delay = st.slider(
            "Factory production delay (days)",
            0,
            21,
            int(base_shock["tier_lead_time_delays"].get("factory", 0)),
            1,
            help="Extra manufacturing/raw-material lead time at the Factory. Higher -> longer recovery lag and much larger panic ordering in Mode A.",
        )
        t_cap = st.slider(
            "Transport capacity ratio",
            0.40,
            1.00,
            float(base_shock["transport_capacity_ratio"]),
            0.05,
            help="Share of normal truck/freight capacity available (e.g. 0.70 = 30% driver shortage). Lower -> bottlenecked shipments, higher backorders, and Mode A shortage gaming.",
        )
        tariff = st.slider(
            "Tariff / COGS increase (%)",
            0,
            25,
            int(round(float(base_shock["tariff_cogs_increase_pct"]) * 100)),
            1,
            help="Extra import tariff or raw-material cost increase during the shock. Higher -> directly compresses Net Profit Margin (%) without changing unit volume.",
        )
        delays_dict = {}
        if ret_delay > 0:
            delays_dict["retail_store"] = ret_delay
        if dist_delay > 0:
            delays_dict["distributor"] = dist_delay
        if fac_delay > 0:
            delays_dict["factory"] = fac_delay
        custom_shock_cfg = {
            "label": "Custom Dashboard Scenario",
            "demand_multiplier": d_mult,
            "shock_start_day": s_start,
            "shock_duration_days": s_dur,
            "tier_lead_time_delays": delays_dict,
            "transport_capacity_ratio": t_cap,
            "freight_cost_multiplier": 1.25 if t_cap < 1.0 else 1.0,
            "tariff_cogs_increase_pct": tariff / 100.0,
        }

    with st.expander("Optional: test custom Mode B policy"):
        enable_custom_pol = st.checkbox(
            "Include my custom policy in simulation",
            value=False,
            help="Adds your manually tuned policy to the Digital Twin scorecard so you can compare it directly against the AI-generated policies.",
        )
        custom_policy_cfg = None
        if enable_custom_pol:
            c_alpha = st.slider(
                "Order smoothing alpha",
                0.08,
                0.45,
                0.16,
                0.02,
                help="Controls how aggressively orders react to inventory gaps. Higher -> faster reaction, but HIGHER Bullwhip swings; Lower -> steadier factory production & LOWER Bullwhip, but slower reaction to sudden spikes.",
            )
            c_z = st.slider(
                "Dynamic safety stock z-score",
                1.00,
                2.58,
                1.80,
                0.05,
                help="Confidence level for safety stock buffer (1.65 ≈ 95% service, 2.33 ≈ 99%). Higher -> fewer lost sales, but higher warehouse holding & spoilage cost; Lower -> lower holding cost, higher stockout risk.",
            )
            c_pre = st.slider(
                "Pre-build buffer (days)",
                0.0,
                6.0,
                2.0,
                0.5,
                help="Extra days of stock built BEFORE an upcoming event or shock window. Higher -> protects sales during surges, but too high on perishable FOODS increases spoilage cost.",
            )
            c_tr = st.slider(
                "Cross-store transfer share (%)",
                0,
                35,
                15,
                5,
                help="Max share of a store's shortfall that can be covered by transferring surplus stock from nearby stores. Higher -> prevents lost sales without extra factory orders, at a small transfer cost.",
            )
            c_exp = st.checkbox(
                "Activate expedited freight",
                value=False,
                help="Uses faster rush shipping (cuts transit lead time by 35–50% at ~2x freight cost). ON -> prevents stockouts during severe delays, but lowers profit margin %; OFF -> protects margin.",
            )
            c_ot = st.checkbox(
                "Allow factory overtime",
                value=True,
                help="Lets the Factory produce above normal capacity (+35% labor premium). ON -> prevents upstream backorders during surges at higher cost; OFF -> keeps production cost low and Bullwhip tight.",
            )
            custom_policy_cfg = {
                "policy_name": "Planner_Custom_Policy",
                "smoothing_alpha": c_alpha,
                "service_level_z": c_z,
                "prebuild_days": c_pre,
                "transfer_share": c_tr / 100.0,
                "expedite_transport": c_exp,
                "allow_overtime": c_ot,
                "rationale": "Custom replenishment policy configured by planner in sidebar.",
            }

    run_dash_btn = st.button(
        "Run 4-agent simulation",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
    )

# === PAGE 2: FORECAST REALITY & MODEL HEALTH (DRIFT MONITOR) ===
if active_page == "Forecast Reality & Model Health":
    scope_txt = ", ".join(f"{k}={v}" for k, v in selected_scope.items()) if selected_scope else "All 10 Stores & 140 Products"
    st.subheader(f":material/monitoring: Forecast vs. Reality & Model Health — `{scope_txt}`")
    st.caption(
        "Tracks how close our XGBoost demand forecast stays to actual customer sales across stores, departments, "
        "and individual articles—and flags automatically if model accuracy drifts."
    )

    wk_drift_df, health = compute_weekly_accuracy_and_drift(feed_df, scope=selected_scope)
    feat_drift_df = compute_feature_drift_summary(filter_feed_by_scope(feed_df, selected_scope))
    art_reality_df = compute_article_reality_scorecard(feed_df, scope=selected_scope)

    # Plain-English Traffic Light Banner
    if health.get("health_status") == "Healthy":
        st.success(health["health_note"], title="Model Health: Healthy", icon=":material/check_circle:")
    elif health.get("health_status") == "Watch":
        st.warning(health["health_note"], title="Model Health: Watch", icon=":material/visibility:")
    else:
        st.error(health.get("health_note", "No data available."), title="Model Health: Retrain Needed", icon=":material/error:")

    # Top 4 Standard Industrial Forecast KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Live Forecast Accuracy",
        f"{health.get('test_avg_accuracy_pct', 0):.1f}%",
        f"{health.get('accuracy_drift_pts', 0):+.2f} pts vs Validation",
        border=True,
        help="Weekly volume-weighted Forecast Accuracy (100% minus Weekly WMAPE). Higher is better.",
    )
    m2.metric(
        "Validation Baseline Accuracy",
        f"{health.get('val_avg_accuracy_pct', 0):.1f}%",
        "Weeks 1–4 benchmark",
        border=True,
        help="Average weekly accuracy achieved on the 4-week validation window before live Test weeks.",
    )
    m3.metric(
        "Live Forecast Bias",
        f"{health.get('test_avg_bias_pct', 0):+.1f}%",
        "Target: within ±5%",
        border=True,
        help="Positive (+) means over-forecasting (warehouse overstock risk); Negative (-) means under-forecasting (store stockout risk).",
    )
    m4.metric(
        "Model Health Status",
        health.get("health_status", "N/A"),
        "Auto-checked weekly",
        border=True,
        help="Healthy: accuracy drift < 3 pts & bias within ±5%. Watch: minor shift. Retrain Needed: accuracy drop > 6 pts or bias > 10%.",
    )

    # Chart 1: Daily Actual vs. XGBoost Forecast Reality Check for the Selected Scope
    scoped_feed = filter_feed_by_scope(feed_df, selected_scope)
    daily_reality = (
        scoped_feed.groupby("date", as_index=False)[["sales", "final_forecast", "trend_forecast_28_days"]]
        .sum()
        .sort_values("date")
    )
    c1, c2 = st.columns(2)
    with c1:
        fig_real = go.Figure()
        fig_real.add_trace(go.Scatter(x=daily_reality["date"], y=daily_reality["sales"], name="Actual Customer Sales", line=dict(color="#1f77b4", width=2.5)))
        fig_real.add_trace(go.Scatter(x=daily_reality["date"], y=daily_reality["final_forecast"], name="XGBoost Forecast", line=dict(color="#2ca02c", width=2.5)))
        fig_real.add_trace(go.Scatter(x=daily_reality["date"], y=daily_reality["trend_forecast_28_days"], name="Simple 28-Day Average", line=dict(color="#ff7f0e", dash="dash")))
        fig_real.update_layout(
            title=f"Daily Forecast vs. Reality (56 Days) — {scope_txt}",
            yaxis_title="Daily Units",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=55, b=75),
        )
        st.plotly_chart(fig_real, width="stretch")

    with c2:
        if not wk_drift_df.empty:
            fig_drift = go.Figure()
            fig_drift.add_trace(
                go.Scatter(
                    x=wk_drift_df["week_label"],
                    y=wk_drift_df["forecast_accuracy_pct"],
                    name="XGBoost Accuracy (%)",
                    mode="lines+markers",
                    line=dict(color="#2ca02c", width=3),
                )
            )
            fig_drift.add_trace(
                go.Scatter(
                    x=wk_drift_df["week_label"],
                    y=wk_drift_df["trend_accuracy_pct"],
                    name="Simple 28-Day Average (%)",
                    mode="lines+markers",
                    line=dict(color="#ff7f0e", dash="dash"),
                )
            )
            fig_drift.update_layout(
                title="8-Week Accuracy Drift Monitor (Validation W1–4 vs. Live Test W5–8)",
                yaxis_title="Forecast Accuracy (%)",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                margin=dict(l=20, r=20, t=55, b=80),
            )
            st.plotly_chart(fig_drift, width="stretch")

    # 4-Quadrant Article Attention Matrix (Actual Demand vs. Forecast Accuracy)
    if not art_reality_df.empty and len(art_reality_df) > 1:
        st.subheader(":material/crisis_alert: Article Attention Matrix (Actual Demand vs. Forecast Accuracy)")
        acc_target = 65.0 if selected_scope.get("store_id") else 75.0
        demand_med = float(art_reality_df["actual_28d_units"].median())
        plot_art = art_reality_df.copy()

        def _quadrant(row):
            high_d = row["actual_28d_units"] >= demand_med
            high_a = row["forecast_accuracy_pct"] >= acc_target
            if high_d and not high_a:
                return "High Demand · Low Accuracy (Immediate Attention)"
            if high_d and high_a:
                return "High Demand · High Accuracy (Star Performers)"
            if not high_d and not high_a:
                return "Low Demand · Low Accuracy (Monitor / Long-Tail)"
            return "Low Demand · High Accuracy (Stable Low-Volume)"

        plot_art["quadrant"] = plot_art.apply(_quadrant, axis=1)
        quad_colors = {
            "High Demand · Low Accuracy (Immediate Attention)": "#d62728",
            "High Demand · High Accuracy (Star Performers)": "#2ca02c",
            "Low Demand · Low Accuracy (Monitor / Long-Tail)": "#ff7f0e",
            "Low Demand · High Accuracy (Stable Low-Volume)": "#1f77b4",
        }
        fig_quad = px.scatter(
            plot_art,
            x="actual_28d_units",
            y="forecast_accuracy_pct",
            color="quadrant",
            color_discrete_map=quad_colors,
            hover_data=["item_id", "dept_id", "forecast_28d_units", "forecast_bias_pct", "tracking_status"],
            title=f"Each Dot = 1 Article (Accuracy Benchmark = {acc_target:.0f}% | Median Demand = {demand_med:.0f} units)",
            labels={
                "actual_28d_units": "Actual 28-Day Demand (Units)",
                "forecast_accuracy_pct": "Forecast Accuracy (%)",
                "quadrant": "Action Quadrant",
            },
        )
        fig_quad.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="white")))
        fig_quad.add_vline(x=demand_med, line_dash="dash", line_color="#aaaaaa", annotation_text="Median Demand")
        fig_quad.add_hline(y=acc_target, line_dash="dash", line_color="#d62728", annotation_text=f"Target ({acc_target:.0f}%)")
        fig_quad.update_layout(
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=55, b=95),
            height=480,
        )
        st.plotly_chart(fig_quad, width="stretch")

        urgent_df = plot_art[plot_art["quadrant"] == "High Demand · Low Accuracy (Immediate Attention)"].sort_values(
            "actual_28d_units", ascending=False
        )
        if not urgent_df.empty:
            st.warning(
                f"**{len(urgent_df)} high-demand articles** sit below the {acc_target:.0f}% accuracy benchmark and need immediate attention: "
                f"`{', '.join(urgent_df['item_id'].head(8).tolist())}`",
                title="Immediate Attention Articles (High Demand · Low Accuracy)",
                icon=":material/priority_high:",
            )
        else:
            st.success(
                f"All high-demand articles in this selection meet or exceed the {acc_target:.0f}% forecast accuracy benchmark!",
                title="Zero High-Demand Accuracy Alerts",
                icon=":material/check_circle:",
            )

    st.subheader("Data & Input Signal Stability (Drift Check)")
    st.dataframe(feat_drift_df, width="stretch", hide_index=True)

    st.subheader("Article-Level Forecast vs. Reality Scorecard (28-Day Live Test)")
    st.dataframe(art_reality_df, width="stretch", hide_index=True)
    st.stop()

def _execute_with_live_agent_steps(
    mode: str,
    scope: dict | None = None,
    preset_key: str | None = None,
    shock_cfg: dict | None = None,
    user_query: str | None = None,
    custom_policy: dict | None = None,
) -> dict:
    """Run Agents 1 -> 2 -> 3 -> 4 sequentially with a live st.status timeline."""
    effective_use_llm = bool(use_llm and selected_llm_model != "offline")

    with st.status("Starting AI Control Tower...", expanded=True) as status:
        if mode == "chatbot":
            st.write(":material/shield: **Security Guardrail & Agent 1 (Demand & Signal):** Screening prompt, parsing entities, and verifying dataset...")
        else:
            st.write(":material/radar: **Agent 1 (Demand & Signal):** Loading XGBoost forecast & scanning surging articles...")

        demand_brief = run_demand_signal_agent(
            mode=mode,
            scope=scope,
            preset_key=preset_key,
            shock_cfg=shock_cfg,
            user_query=user_query,
            feed_df=feed_df,
            risk_df=risk_df,
            sc_config=sc_config,
            llm_model=selected_llm_model,
            horizon_days=sim_horizon_days,
        )

        if demand_brief.get("guardrail_blocked"):
            st.write(f":material/gpp_bad: **Stopped at Security Guardrail** (`{demand_brief.get('guardrail_category')}`) — Agents 2, 3 & 4 skipped.")
            status.update(label="Stopped at Agent 1 — Blocked by Security Guardrail", state="error", expanded=True)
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
            st.write(":material/search_off: **Stopped at Agent 1** — Requested store/state/department/article not found in dataset. Agents 2, 3 & 4 skipped.")
            status.update(label="Stopped at Agent 1 — Entity Not Found in Dataset", state="error", expanded=True)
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

        st.write(
            f":material/check_circle: **Agent 1 Done:** Verified `{demand_brief['scope'] or 'ALL_NETWORK'}` "
            f"(`{demand_brief['scope_meta']['num_series']}` series, {demand_brief['forecast_diagnostics'].get('surging_articles_count', 0)} surging SKUs)."
        )

        st.write(":material/inventory: **Agent 2 (Inventory & Planning):** Designing product-aware procurement & factory playbooks...")
        candidates = generate_candidate_policies(demand_brief, sc_config=sc_config, custom_policy=custom_policy)
        st.write(f":material/check_circle: **Agent 2 Done:** Generated **{len(candidates)}** playbooks.")

        st.write(f":material/science: **Agent 3 (4-Tier Beer Game Twin):** Stress-testing Mode A vs. all {len(candidates)} playbooks over {sim_horizon_days} days...")
        sim_result = run_simulation_agent(
            demand_brief,
            candidates,
            sc_config=sc_config,
            enable_llm_fallback=effective_use_llm,
            enable_llm_summary=False,
        )
        fb_note = f" (Fallback: `{sim_result['fallback_source']}`)" if sim_result["fallback_triggered"] else ""
        st.write(
            f":material/check_circle: **Agent 3 Done:** Winner `{sim_result['best_policy_name']}` "
            f"(Bullwhip `{sim_result['best_mode_b_kpis']['factory_bullwhip']:.2f}x`){fb_note}."
        )

        st.write(f":material/verified: **Agent 4 (Executive Advisor · `{selected_llm_model}`):** Writing plain-language P&L & action plan...")
        coordination = run_coordinating_agent(
            demand_brief, sim_result, use_llm_memo=effective_use_llm, llm_model=selected_llm_model
        )
        surging_tbl = run_surging_articles_batch(
            demand_brief, feed_df=feed_df, risk_df=risk_df, sc_config=sc_config, top_n=8
        )
        st.write(f":material/check_circle: **Agent 4 Done:** Brief ready (`{coordination['memo_source']}`).")
        status.update(label="All 4 Agents Completed — Coordinated Plan Ready!", state="complete", expanded=False)

    return {
        "guardrail_blocked": False,
        "entity_not_found": False,
        "demand_brief": demand_brief,
        "candidate_policies": candidates,
        "simulation": sim_result,
        "coordination": coordination,
        "surging_articles_table": surging_tbl,
    }


# === PAGE 1: AI CONTROL TOWER (ALWAYS VISIBLE) + FLOATING BOTTOM-RIGHT CHAT BUBBLE ===
if run_dash_btn or st.session_state["ct_result"] is None:
    st.session_state["ct_result"] = _execute_with_live_agent_steps(
        mode="dashboard",
        scope=selected_scope,
        preset_key=selected_preset if not customize_shock else None,
        shock_cfg=custom_shock_cfg,
        custom_policy=custom_policy_cfg,
    )

with st.popover(":material/smart_toy: AI Copilot (EN / DE)", key="app_copilot_bubble"):
    st.markdown("##### :material/smart_toy: Bullwhip AI Copilot")
    st.caption("Ask in English or German—valid scenarios automatically recalculate and update the dashboard.")

    q_c1, q_c2, q_c3 = st.columns(3)
    quick_q = None
    if q_c1.button("EN · CA_3 +30%", width="stretch", key="app_chip_en"):
        quick_q = "What happens if demand for FOODS_3 in CA_3 jumps 30% for the next 14 days while our factory has a 10 day delivery delay?"
    if q_c2.button("DE · CA_3 +30%", width="stretch", key="app_chip_de"):
        quick_q = "Was passiert, wenn die Nachfrage für FOODS_3 in der Filiale CA_3 für die nächsten 14 Tage um 30% steigt und unser Werk 10 Tage Lieferverzögerung hat?"
    if q_c3.button("Snow · WI", width="stretch", key="app_chip_snow"):
        quick_q = "Heavy snow warning in Wisconsin for FOODS next week — how should we protect fill rate and suppress Bullwhip?"

    chat_box = st.container(height=300, border=True)
    with chat_box:
        for msg in st.session_state["app_chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with st.form("app_copilot_chat_form", clear_on_submit=True):
        f_col1, f_col2 = st.columns([4.2, 1.0], vertical_alignment="bottom")
        typed_q = f_col1.text_input(
            "Your supply chain question",
            placeholder="e.g., Check FOODS_3 in CA_3 +30% 14d + 10d delay...",
            label_visibility="collapsed",
        )
        send_clicked = f_col2.form_submit_button("Send", type="primary", width="stretch")

    incoming_q = quick_q or (typed_q.strip() if send_clicked and typed_q.strip() else None)
    if incoming_q:
        st.session_state["app_chat_history"].append({"role": "user", "content": incoming_q})
        chat_res = _execute_with_live_agent_steps(
            mode="chatbot",
            user_query=incoming_q,
            custom_policy=custom_policy_cfg,
        )
        if chat_res.get("guardrail_blocked"):
            reply = f":material/gpp_bad: **Blocked by Safety Guardrail ({chat_res.get('guardrail_category')}):** {chat_res.get('guardrail_reason')}"
        elif chat_res.get("entity_not_found"):
            reply = f":material/search_off: **Not Found in Dataset (Stopped at Agent 1):** {chat_res.get('entity_error_message')}"
        else:
            st.session_state["ct_result"] = chat_res
            c_mb = chat_res["simulation"]["best_mode_b_kpis"]
            c_lang = chat_res["demand_brief"].get("response_language", "en")
            c_scope = ", ".join(f"{k}={v}" for k, v in chat_res["demand_brief"]["scope"].items()) or "All Network"
            if c_lang == "de":
                reply = (
                    f":material/check_circle: **Fertig!** Berechnung für `{c_scope}` abgeschlossen:\n"
                    f"- **Werk-Peitscheneffekt:** `{c_mb['factory_bullwhip']:.2f}x` (`-{c_mb['bullwhip_reduction_pct']:.1f}%`)\n"
                    f"- **Lieferfähigkeit:** `{c_mb['fill_rate_pct']:.1f}%` · **Nettogewinn:** `${c_mb['net_profit_usd']:,.2f}` (`{c_mb['net_profit_margin_pct']:.1f}%` Marge)\n\n"
                    f"**Bitte prüfen Sie das aktualisierte Dashboard im Hintergrund!**"
                )
            else:
                reply = (
                    f":material/check_circle: **Calculation complete** for `{c_scope}`:\n"
                    f"- **Factory Bullwhip:** `{c_mb['factory_bullwhip']:.2f}x` (`-{c_mb['bullwhip_reduction_pct']:.1f}%`)\n"
                    f"- **Fill Rate:** `{c_mb['fill_rate_pct']:.1f}%` · **Net Profit:** `${c_mb['net_profit_usd']:,.2f}` (`{c_mb['net_profit_margin_pct']:.1f}%` margin)\n\n"
                    f"**Please check the updated dashboard behind this window!**"
                )
        st.session_state["app_chat_history"].append({"role": "assistant", "content": reply})
        st.rerun()

res = st.session_state["ct_result"]
if res is None:
    st.stop()

if res.get("guardrail_blocked"):
    st.error(
        f"{res.get('guardrail_reason', 'Request blocked by safety guardrail.')}",
        title="Security & Safety Guardrail Blocked Request",
        icon=":material/gpp_bad:",
    )
    st.stop()

if res.get("entity_not_found"):
    st.warning(
        res.get("entity_error_message", "Requested store, state, department, or article does not exist in our dataset."),
        title="Entity Not Found in Dataset (Zero Hallucination Guard)",
        icon=":material/search_off:",
    )
    st.stop()

brief = res["demand_brief"]
sim = res["simulation"]
coord = res["coordination"]
ma = sim["mode_a_kpis"]
mb = sim["best_mode_b_kpis"]

# Surface anti-hallucination warning if vague disruption was detected
if brief["needs_clarification"]:
    st.warning(
        f"{brief['clarification_note']} Showing bounded sensitivity sweep across {brief['sensitivity_delay_range']} delay days in the P&L & Trade-Offs tab.",
        title="Clarification recommended — vague disruption duration",
        icon=":material/warning:",
    )

# === Main 4-Tab Executive & Operational Layout ===
tab_exec, tab_pnl, tab_twin, tab_forecast = st.tabs(
    [
        ":material/dashboard: Executive Control Tower",
        ":material/compare_arrows: P&L & Policy Trade-Offs",
        ":material/inventory_2: 4-Tier Beer Game Digital Twin",
        ":material/insights: Phase 1 Forecasting & SKU Risk",
    ]
)

with tab_exec:
    # Context strip
    active_days = int(brief["scope_meta"].get("num_days", 56))
    scope_label = ", ".join(f"{k}={v}" for k, v in brief["scope"].items()) if brief["scope"] else "Full 140-SKU Network"
    st.markdown(
        f"**Active Scenario:** `{brief['shock_cfg']['label']}` · **Scope:** `{scope_label}` "
        f"(`{brief['scope_meta']['num_series']}` series, `{active_days}` days) · "
        f"**Winning Tier:** `{mb['decision_tier']}` · "
        f"**Parser:** `{brief['parser_source']}` · **Memo:** `{coord['memo_source']}`"
    )

    # Top 5 KPI Cards (consistent border=True, deltas, and plain-English hover tooltips)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Factory Bullwhip Ratio",
        f"{mb['factory_bullwhip']:.2f}x",
        f"{-mb['bullwhip_reduction_pct']:+.1f}% vs Mode A ({ma['factory_bullwhip']:.2f}x)",
        delta_color="inverse",
        border=True,
        help="Measures how wildly Factory orders swing compared to real customer demand. Closer to 1.0x (or below) = calm, stable factory; >2.0x = severe Bullwhip swings.",
    )
    k2.metric(
        "Retail Fill Rate",
        f"{mb['fill_rate_pct']:.2f}%",
        f"{mb['fill_rate_gain_pts']:+.2f} pts vs Mode A",
        border=True,
        help="Percentage of customer demand successfully fulfilled from store shelves without stockouts. Target >= 98% for Tier 1.",
    )
    k3.metric(
        "Lost Revenue Saved",
        f"${mb['lost_revenue_saved_usd']:,.2f}",
        f"Mode B lost: ${mb['lost_revenue_usd']:,.2f}",
        border=True,
        help="Sales dollars protected by preventing store stockouts compared to Traditional Siloed Mode A.",
    )
    k4.metric(
        f"Net Profit ({active_days}d)",
        f"${mb['net_profit_usd']:,.2f}",
        f"${mb['net_profit_gain_usd']:+,.2f} vs Mode A",
        border=True,
        help="Revenue minus product cost and all supply chain costs (storage, spoilage, shipping, transfers, overtime, and backorder penalties).",
    )
    k5.metric(
        "Net Profit Margin",
        f"{mb['net_profit_margin_pct']:.2f}%",
        f"{mb['margin_delta_pts']:+.2f} pts vs Mode A",
        border=True,
        help="Share of revenue kept as Net Profit. During extreme high-demand surges, margin % may dip slightly if rush shipping is used while total Net Profit ($) still rises.",
    )

    # Executive S&OP Brief + Procurement & Production Cards
    left_col, right_col = st.columns([1.35, 1.0])
    with left_col:
        with st.container(border=True):
            st.subheader(":material/assignment_turned_in: Agent 4 — Executive S&OP Decision Brief")
            st.markdown(coord["executive_memo"])

    with right_col:
        proc = coord["procurement_adjustments"]
        prod = coord["production_adjustments"]
        with st.container(border=True):
            st.subheader(":material/local_shipping: Coordinated Procurement Adjustments")
            st.markdown(
                f"- **Winning Policy:** `{coord['recommended_policy_name']}`\n"
                f"- **Shared Forecast:** Broadcast to all 4 tiers (`alpha={proc['smoothing_alpha']}`, `z={proc['dynamic_safety_stock_z']}`)\n"
                f"- **Pre-Build / Transfers:** `{proc['prebuild_days']}d` pre-build · `{proc['cross_store_transfer_share_pct']}%` transfer share\n"
                f"- **Expedited Freight:** `{'Active' if proc['expedite_transport_enabled'] else 'Off'}`\n"
                f"- **Warehouse Peak Order Cut:** **`-{proc['warehouse_peak_order_reduction_pct']}%`**"
            )
        with st.container(border=True):
            st.subheader(":material/factory: Coordinated Production Adjustments")
            st.markdown(
                f"- **Target Factory Run-Rate:** **`{prod['factory_avg_daily_production_units']}` units/day**\n"
                f"- **Factory Peak Order Cut:** `{prod['factory_peak_order_mode_a_units']}` → **`{prod['factory_peak_order_mode_b_units']}` units/day (`-{prod['factory_peak_order_reduction_pct']}%`)**\n"
                f"- **Overtime Policy:** `{'Allowed' if prod['overtime_allowed'] else 'Disabled'}` "
                f"(`Mode A: ${prod['overtime_cost_mode_a_usd']:,.2f}` → `Mode B: ${prod['overtime_cost_mode_b_usd']:,.2f}`)"
            )

    st.plotly_chart(
        _build_bullwhip_wave_chart(sim["mode_a_trace"], sim["best_mode_b_trace"], sim["best_policy_name"]),
        width="stretch",
    )

    # Forecast-Driven Auto-Flagged Surging Articles Table (Connects XGBoost Directly to Agents!)
    surging_tbl = res.get("surging_articles_table")
    surging_cnt = brief["forecast_diagnostics"].get("surging_articles_count", 0)
    st.subheader(":material/trending_up: Forecast-Driven Article Action Table (Auto-Detected from XGBoost)")
    st.caption(
        f"Our XGBoost demand model automatically scanned all articles in `{scope_label}` and flagged "
        f"**{surging_cnt} articles** with real forecasted demand surges. Below are the top articles simulated "
        "individually through the 4-Tier Digital Twin with recommended actions."
    )
    if surging_tbl is not None and not surging_tbl.empty:
        st.dataframe(surging_tbl, width="stretch", hide_index=True)
    else:
        st.info("No surging articles flagged in this selection.", icon=":material/info:")

with tab_pnl:
    st.subheader("3-Tier Executive Priority & P&L Trade-Off Comparison")
    tier_reps = sim["tier_representatives"]
    if tier_reps:
        t_cols = st.columns(len(tier_reps))
        for idx, (t_label, t_kpi) in enumerate(tier_reps.items()):
            with t_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{t_label}**")
                    st.caption(f"Policy: `{t_kpi['policy_name']}`")
                    st.markdown(
                        f"- **Factory Bullwhip:** `{t_kpi['factory_bullwhip']:.2f}x`\n"
                        f"- **Fill Rate:** `{t_kpi['fill_rate_pct']:.2f}%` (Lost Rev: `${t_kpi['lost_revenue_usd']:,.2f}`)\n"
                        f"- **Gross Revenue:** `${t_kpi['gross_revenue_usd']:,.2f}`\n"
                        f"- **Supply Chain Cost:** `${t_kpi['total_sc_cost_usd']:,.2f}`\n"
                        f"- **Net Profit:** **`${t_kpi['net_profit_usd']:,.2f}`** (`{t_kpi['net_profit_margin_pct']:.2f}%` margin)"
                    )

    st.plotly_chart(_build_cost_breakdown_chart(ma, mb), width="stretch")

    st.subheader("Full Policy Simulation Scorecard (Mode A vs. All Evaluated Mode B Policies)")
    if sim["fallback_triggered"]:
        st.info(f"Agent 2 fallback refinement loop was triggered (`{sim['fallback_source']}`).", icon=":material/autorenew:")
    display_cols = [
        "policy_name",
        "decision_tier",
        "factory_bullwhip",
        "fill_rate_pct",
        "gross_revenue_usd",
        "lost_revenue_usd",
        "total_sc_cost_usd",
        "net_profit_usd",
        "net_profit_margin_pct",
    ]
    st.dataframe(sim["scorecard_df"][display_cols], width="stretch", hide_index=True)

    if sim["sensitivity_sweep"]:
        st.subheader("Bounded Delay Sensitivity Sweep (Anti-Hallucination Range)")
        sweep_df = pd.DataFrame(sim["sensitivity_sweep"])
        st.dataframe(sweep_df, width="stretch", hide_index=True)

with tab_twin:
    st.caption(
        "Powered by our upgraded **4-Tier Asymmetric Beer Game Simulation** (`src/digital_twin.py` + `supply_chain_config.json`): "
        "orders flow upstream (**Retail Store → Regional Warehouse → Distributor → Factory**) while shipments flow downstream with real lead-time delays, storage limits, spoilage, and overtime."
    )
    st.plotly_chart(_build_bullwhip_ladder_chart(ma, mb), width="stretch")

    tier_labels = {t: sc_config["tiers"][t]["label"] for t in TIER_ORDER}
    selected_tier = st.segmented_control(
        "Inspect supply chain tier",
        options=TIER_ORDER,
        default="factory",
        format_func=lambda t: tier_labels[t],
    )
    if selected_tier:
        st.plotly_chart(
            _build_tier_deep_dive_chart(
                sim["mode_a_trace"], sim["best_mode_b_trace"], selected_tier, tier_labels[selected_tier]
            ),
            width="stretch",
        )

    with st.expander("View underlying 4-tier asymmetric parameters (supply_chain_config.json)"):
        tier_cfg_rows = [
            {
                "Tier": sc_config["tiers"][t]["label"],
                "Annual Holding %": f"{sc_config['tiers'][t]['annual_holding_cost_pct'] * 100:.0f}%",
                "Base Lead Time (d)": sc_config["tiers"][t]["base_lead_time_days"],
                "Storage Cap (days)": sc_config["tiers"][t]["storage_capacity_days_of_cover"],
                "COGS % of Retail": f"{sc_config['tiers'][t]['cogs_pct_of_retail_price'] * 100:.0f}%",
                "Backorders Allowed": sc_config["tiers"][t]["backorder_allowed"],
            }
            for t in TIER_ORDER
        ]
        st.dataframe(pd.DataFrame(tier_cfg_rows), width="stretch", hide_index=True)

with tab_forecast:
    st.subheader("Phase 1 — Volume-Weighted Forecast Accuracy (CUDA XGB_Lean_Model, 28-Day Test)")
    if "overall" in phase1_tables:
        ov = phase1_tables["overall"].iloc[0]
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Store-SKU Weekly WMAPE", f"{ov['pooled_weekly_wmape_pct']:.2f}%", f"-{ov['weekly_wmape_improvement_pts']:.2f} pts vs 28d Trend", delta_color="inverse", border=True)
        f2.metric("Network Weekly WMAPE (10 Stores)", f"{ov['network_weekly_wmape_pct']:.2f}%", f"Trend: {ov['trend_network_weekly_wmape_pct']:.2f}%", border=True)
        f3.metric("Forecast Bias (%)", f"{ov['forecast_bias_pct']:+.2f}%", "Healthy near-zero bias", border=True)
        f4.metric("28-Day Forecast vs Actual", f"{ov['forecast_units']:,.0f}", f"Actual: {ov['actual_units']:,.0f} units", border=True)

    c_left, c_right = st.columns(2)
    with c_left:
        if "daily_test" in phase1_tables:
            dt = phase1_tables["daily_test"]
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=dt["date"], y=dt["sales"], name="Actual POS Sales", mode="lines+markers"))
            fig_fc.add_trace(go.Scatter(x=dt["date"], y=dt["final_forecast"], name="XGBoost Forecast", mode="lines+markers"))
            fig_fc.add_trace(go.Scatter(x=dt["date"], y=dt["trend_forecast_28_days"], name="Naive 28d Trend", line=dict(dash="dash")))
            fig_fc.update_layout(title="28-Day Test: Daily Total Actual vs. XGBoost Forecast", yaxis_title="Total Units", hovermode="x unified", margin=dict(l=20, r=20, t=55, b=20))
            st.plotly_chart(fig_fc, width="stretch")

    with c_right:
        fig_risk = px.scatter(
            risk_df,
            x="adi",
            y="cv2",
            color="cat_id",
            symbol="demand_class",
            hover_data=["item_id", "dept_id", "val_bias_pct", "val_weekly_wmape_pct"],
            log_x=True,
            log_y=True,
            title="Bullwhip Risk Matrix — 140 SKUs (Syntetos-Boylan ADI vs. CV²)",
        )
        fig_risk.add_vline(x=config.ADI_THRESHOLD, line_dash="dash", line_color="red")
        fig_risk.add_hline(y=config.CV2_THRESHOLD, line_dash="dash", line_color="blue")
        fig_risk.update_layout(margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(fig_risk, width="stretch")

    if "by_dept" in phase1_tables:
        st.subheader("Volume-Weighted Accuracy & Bias by Department")
        dept_cols = [
            "dept_id",
            "actual_units",
            "forecast_units",
            "forecast_bias_pct",
            "pooled_weekly_wmape_pct",
            "network_weekly_wmape_pct",
            "weekly_wmape_improvement_pts",
        ]
        st.dataframe(phase1_tables["by_dept"][dept_cols], width="stretch", hide_index=True)
