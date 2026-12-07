"""Bullwhip AI Control Twin — Executive Light-Mode Presentation App (app_executive.py).

Clean, colorful, presentation-grade Light Mode interface matching the pitch deck palette
(#0F172A Executive Navy, #2563EB Accent Blue, #10B981 Emerald AI Win, #EF4444 Mode A Risk).
Leaves the original ``app.py`` completely untouched.

Launch:
    streamlit run app_executive.py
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
from src.agents.llm_client import get_provider_status
from src.agents.simulation_agent import run_simulation_agent
from src.demand_forecasting.model_training.drift_monitor import (
    compute_article_reality_scorecard,
    compute_feature_drift_summary,
    compute_weekly_accuracy_and_drift,
    filter_feed_by_scope,
)
from src.digital_twin import TIER_ORDER, load_supply_chain_config, load_twin_inputs
from src.logger import get_logger


logger = get_logger("app_executive")

# Consistent Executive Light-Mode Palette
C_NAVY = "#0F172A"
C_BLUE = "#2563EB"
C_EMERALD = "#10B981"
C_EMERALD_DARK = "#059669"
C_RED = "#EF4444"
C_AMBER = "#F59E0B"
C_SLATE = "#64748B"

st.set_page_config(
    page_title="Bullwhip AI Control Twin · Executive Edition",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=3600)
def get_cached_twin_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load demand feed, 140-SKU risk profile, and supply_chain_config.json once."""
    feed_df, risk_df = load_twin_inputs()
    sc_config = load_supply_chain_config()
    return feed_df, risk_df, sc_config


@st.cache_data(ttl=3600)
def get_cached_phase1_tables() -> dict[str, pd.DataFrame]:
    """Load Phase 1 headline evaluation CSVs."""
    files = {
        "overall": config.EDA_CSV_DIR / "model_test_headline_overall.csv",
        "by_cat": config.EDA_CSV_DIR / "model_test_headline_by_cat.csv",
        "by_dept": config.EDA_CSV_DIR / "model_test_headline_by_dept.csv",
        "daily_test": config.EDA_CSV_DIR / "model_test_daily_actual_vs_forecast.csv",
    }
    return {k: pd.read_csv(p) for k, p in files.items() if p.exists()}


def _style_light_chart(fig: go.Figure, title: str, yaxis_title: str, height: int = 410) -> go.Figure:
    """Apply uniform executive light-mode styling with zero legend/title collisions."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=16, color=C_NAVY)),
        yaxis_title=yaxis_title,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        height=height,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color=C_NAVY),
        ),
        margin=dict(l=24, r=24, t=58, b=82),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    return fig


def _build_bullwhip_wave_chart(
    trace_a: pd.DataFrame,
    trace_b: pd.DataFrame,
    best_name: str,
    shock_cfg: dict,
) -> go.Figure:
    """Plot POS Demand vs. Mode A panic vs. Mode B smooth factory orders with shaded shock window."""
    fig = go.Figure()

    # Highlight active disruption window when duration > 0
    s_dur = int(shock_cfg.get("shock_duration_days", 0))
    s_start = int(shock_cfg.get("shock_start_day", 15))
    if s_dur > 0 and len(trace_a) >= s_start:
        x0 = trace_a.iloc[max(0, s_start - 1)]["date"]
        x1 = trace_a.iloc[min(len(trace_a) - 1, s_start + s_dur - 2)]["date"]
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(245, 158, 11, 0.14)",
            line_width=0,
            annotation_text="Active Disruption Window",
            annotation_position="top left",
            annotation_font=dict(color="#B45309", size=11),
        )

    fig.add_trace(
        go.Scatter(
            x=trace_a["date"],
            y=trace_a["pos_demand"],
            name="Real Customer Demand (POS)",
            line=dict(color=C_BLUE, width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trace_a["date"],
            y=trace_a["factory_order"],
            name="Mode A · Traditional Siloed Factory Orders",
            line=dict(color=C_RED, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.07)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trace_b["date"],
            y=trace_b["factory_order"],
            name=f"Mode B · AI Control Twin ({best_name})",
            line=dict(color=C_EMERALD, width=3.2),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.10)",
        )
    )
    return _style_light_chart(
        fig,
        f"Bullwhip Effect Wave — Customer Demand vs. Factory Orders ({len(trace_a)}-Day Beer Game)",
        "Daily Units",
        height=430,
    )


def _build_bullwhip_ladder_chart(mode_a_kpis: dict, mode_b_kpis: dict) -> go.Figure:
    """Grouped bar chart comparing Bullwhip Ratio across all 4 asymmetric tiers."""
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
            go.Bar(
                name="Mode A · Traditional Siloed",
                x=tiers,
                y=a_vals,
                marker_color=C_RED,
                text=[f"{v:.2f}x" for v in a_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Mode B · AI Control Twin",
                x=tiers,
                y=b_vals,
                marker_color=C_EMERALD,
                text=[f"{v:.2f}x" for v in b_vals],
                textposition="outside",
            ),
        ]
    )
    fig.add_hline(y=1.5, line_dash="dash", line_color=C_AMBER, annotation_text="Tier 1 Stability Target (1.5x)")
    fig.update_layout(barmode="group")
    return _style_light_chart(fig, "4-Tier Beer Game Bullwhip Amplification Ladder", "Order Volatility Ratio (x)", height=410)


def _build_cost_breakdown_chart(mode_a_kpis: dict, mode_b_kpis: dict) -> go.Figure:
    """Grouped bar chart comparing supply-chain cost components & lost sales."""
    components = [
        ("Lost Sales", "lost_revenue_usd"),
        ("Holding", "holding_cost_usd"),
        ("Spoilage", "spoilage_cost_usd"),
        ("Freight", "freight_cost_usd"),
        ("Transfers", "transfer_cost_usd"),
        ("Overtime", "overtime_cost_usd"),
        ("Backorders", "backorder_penalty_usd"),
    ]
    labels = [c[0] for c in components]
    a_vals = [mode_a_kpis.get(c[1], 0.0) for c in components]
    b_vals = [mode_b_kpis.get(c[1], 0.0) for c in components]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Mode A · Traditional Siloed",
                x=labels,
                y=a_vals,
                marker_color=C_RED,
                text=[f"${v:,.0f}" if v >= 1 else "" for v in a_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Mode B · AI Control Twin",
                x=labels,
                y=b_vals,
                marker_color=C_EMERALD,
                text=[f"${v:,.0f}" if v >= 1 else "" for v in b_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    return _style_light_chart(fig, "Supply Chain Cost & Lost Sales Breakdown ($)", "USD ($)", height=400)


def _build_tier_deep_dive_chart(trace_a: pd.DataFrame, trace_b: pd.DataFrame, tier_key: str, tier_label: str) -> go.Figure:
    """Compare Mode A vs. Mode B inventory and order trajectories for a selected Beer Game tier."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=trace_a["date"], y=trace_a[f"{tier_key}_inv"], name="Mode A Inventory", line=dict(color=C_RED, dash="dash")))
    fig.add_trace(go.Scatter(x=trace_b["date"], y=trace_b[f"{tier_key}_inv"], name="Mode B Inventory", line=dict(color=C_EMERALD, width=2.8)))
    fig.add_trace(go.Scatter(x=trace_a["date"], y=trace_a[f"{tier_key}_order"], name="Mode A Orders", line=dict(color=C_AMBER, width=1.8)))
    fig.add_trace(go.Scatter(x=trace_b["date"], y=trace_b[f"{tier_key}_order"], name="Mode B Orders", line=dict(color=C_BLUE, width=2.4)))
    return _style_light_chart(fig, f"{tier_label} — Daily Inventory & Orders (Mode A vs. Mode B)", "Units", height=410)


# === Load Cached Data & Initialize State ===
feed_df, risk_df, sc_config = get_cached_twin_data()
phase1_tables = get_cached_phase1_tables()
providers = get_provider_status()

if "exec_ct_result" not in st.session_state:
    st.session_state["exec_ct_result"] = None
if "exec_bot_mode" not in st.session_state:
    st.session_state["exec_bot_mode"] = False
if "exec_chat_history" not in st.session_state:
    st.session_state["exec_chat_history"] = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm your **Bullwhip AI Copilot** (English & Deutsch). "
                "Ask about any store, department, or article—I'll run the 4 agents and update the live dashboard automatically!"
            ),
        }
    ]

# Pin the AI Copilot popover button as a floating bottom-right e-commerce style bubble
st.html(
    """
    <style>
    .st-key-copilot_bubble {
        position: fixed !important;
        bottom: 24px !important;
        right: 24px !important;
        z-index: 9999 !important;
        width: auto !important;
    }
    .st-key-copilot_bubble button {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.72rem 1.25rem !important;
        box-shadow: 0 10px 25px rgba(37, 99, 235, 0.35) !important;
        font-weight: 600 !important;
    }
    .st-key-copilot_bubble button:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 30px rgba(37, 99, 235, 0.45) !important;
    }
    </style>
    """
)

# === Executive Top Banner (Clean Native Container) ===
with st.container(border=True):
    h_left, h_right = st.columns([1.9, 1.1], vertical_alignment="center")
    with h_left:
        st.title(":material/hub: Bullwhip AI Control Twin")
        st.caption(
            "Demand Forecasting (Kaggle M5 · CUDA XGBoost)  ·  4-Tier Asymmetric Beer Game Digital Twin  ·  "
            "4 Collaborating Multilingual (EN/DE) AI Agents"
        )
    with h_right:
        active_page = st.segmented_control(
            "Workspace page",
            options=["AI Control Tower", "Forecast Reality & Model Health"],
            default="AI Control Tower",
            label_visibility="collapsed",
        )

# === Sidebar Controls ===
with st.sidebar:
    st.header(":material/tune: Control panel")

    model_options = getattr(
        config,
        "LLM_MODEL_OPTIONS",
        {
            "gpt-4.1": "OpenAI · gpt-4.1 (Recommended — Best EN/DE)",
            "gpt-4.1-mini": "OpenAI · gpt-4.1-mini (Fast & Low Cost)",
            "gpt-4o": "OpenAI · gpt-4o",
            "gemini-3.5-flash": "Google · gemini-3.5-flash (Backup)",
            "offline": "Offline · Deterministic Only",
        },
    )
    model_keys = list(model_options.keys())
    default_idx = 0 if providers.get("openai") else (model_keys.index("gemini-3.5-flash") if providers.get("gemini") and "gemini-3.5-flash" in model_keys else len(model_keys) - 1)
    selected_llm_model = st.selectbox(
        "AI Advisor model",
        options=model_keys,
        index=default_idx,
        format_func=lambda k: model_options[k],
        help="Switch AI models live during your presentation! OpenAI gpt-4.1 is recommended for crisp English & German briefs; Gemini and Offline mode act as instant backups.",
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
        st.info("Offline deterministic mode active.", icon=":material/info:")

    st.divider()
    bot_locked = bool(st.session_state.get("exec_bot_mode", False))
    if bot_locked:
        st.info(
            "Manual filters are paused while **AI Copilot Bot Mode** is controlling the dashboard.",
            title="Bot Mode Active",
            icon=":material/smart_toy:",
        )
        if st.button("Switch back to manual filters", icon=":material/tune:", width="stretch"):
            st.session_state["exec_bot_mode"] = False
            st.rerun()

    st.subheader("1. Supply chain scope")
    cat_opt = st.selectbox("Category", ["ALL", "FOODS", "HOUSEHOLD", "HOBBIES"], index=1, disabled=bot_locked, help="FOODS is perishable (excess stock spoils); HOUSEHOLD & HOBBIES are durable.")
    dept_choices = ["ALL"] + sorted(
        feed_df["dept_id"].unique().tolist()
        if cat_opt == "ALL"
        else feed_df.loc[feed_df["cat_id"] == cat_opt, "dept_id"].unique().tolist()
    )
    dept_default = dept_choices.index("FOODS_3") if "FOODS_3" in dept_choices else 0
    dept_opt = st.selectbox("Department", dept_choices, index=dept_default, disabled=bot_locked, help="Pick a department (20 stratified SKUs) or ALL.")

    state_opt = st.selectbox("State", ["ALL", "CA", "TX", "WI"], index=1, disabled=bot_locked, help="Filter by US state to simulate regional weather or transport disruptions.")
    store_choices = ["ALL"] + sorted(
        feed_df["store_id"].unique().tolist()
        if state_opt == "ALL"
        else feed_df.loc[feed_df["state_id"] == state_opt, "store_id"].unique().tolist()
    )
    store_default = store_choices.index("CA_3") if "CA_3" in store_choices else 0
    store_opt = st.selectbox("Store", store_choices, index=store_default, disabled=bot_locked, help="Inspect one store (e.g. CA_3, #1 revenue store) or ALL stores.")

    art_pool = feed_df
    if cat_opt != "ALL":
        art_pool = art_pool[art_pool["cat_id"] == cat_opt]
    if dept_opt != "ALL":
        art_pool = art_pool[art_pool["dept_id"] == dept_opt]
    article_opt = st.selectbox("Article (SKU)", ["ALL"] + sorted(art_pool["item_id"].unique().tolist()), index=0, disabled=bot_locked, help="Select ALL to auto-scan surging articles, or choose 1 specific SKU.")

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
    st.subheader("2. Beer Game scenario")
    sim_horizon_days = st.slider(
        "Simulation horizon (days)",
        min_value=28,
        max_value=56,
        value=56,
        step=7,
        disabled=bot_locked,
        help="Length of the 4-Tier Beer Game Digital Twin run (default 56 days = 8 weeks). Longer horizons capture the full upstream Bullwhip wave and recovery.",
    )
    presets = sc_config["external_shock_presets"]
    preset_keys = list(presets.keys())
    selected_preset = st.selectbox(
        "Disruption preset",
        options=preset_keys,
        index=preset_keys.index("combined_crisis"),
        format_func=lambda k: presets[k]["label"],
        disabled=bot_locked,
        help="Select a predefined real-world disruption or toggle custom sliders below.",
    )

    customize_shock = st.toggle("Customize disruption sliders", value=False, disabled=bot_locked, help="Adjust demand surge %, tier delays, truck capacity, and tariff rates manually.")
    base_shock = presets[selected_preset]
    custom_shock_cfg = None
    if customize_shock and not bot_locked:
        d_mult = st.slider("Demand multiplier", 0.70, 2.00, float(base_shock["demand_multiplier"]), 0.05, help="Higher -> stronger demand surge & bigger Mode A Bullwhip spike.")
        s_start = st.slider("Shock start day", 5, min(40, sim_horizon_days - 5), min(int(base_shock["shock_start_day"]), sim_horizon_days - 5), 1, help="Day the disruption starts inside the simulation.")
        s_dur = st.slider("Shock duration (days)", 0, 35, int(base_shock["shock_duration_days"]), 1, help="Longer duration -> deeper inventory drain & stronger recovery wave.")
        ret_delay = st.slider("Last-mile delay: WH → Store (d)", 0, 10, int(base_shock["tier_lead_time_delays"].get("retail_store", 0)), 1, help="Extra transit days to store (e.g. weather). Higher -> immediate shelf stockout risk.")
        dist_delay = st.slider("Mid-mile delay: Factory → Dist (d)", 0, 15, int(base_shock["tier_lead_time_delays"].get("distributor", 0)), 1, help="Extra shipping days between Factory & Distributor.")
        fac_delay = st.slider("Factory production delay (d)", 0, 21, int(base_shock["tier_lead_time_delays"].get("factory", 0)), 1, help="Extra manufacturing lead time. Higher -> stronger panic ordering in Mode A.")
        t_cap = st.slider("Transport capacity ratio", 0.40, 1.00, float(base_shock["transport_capacity_ratio"]), 0.05, help="Lower -> truck shortage & backorder buildup.")
        tariff = st.slider("Tariff / COGS increase (%)", 0, 25, int(round(float(base_shock["tariff_cogs_increase_pct"]) * 100)), 1, help="Higher -> directly compresses Net Profit Margin (%).")
        delays_dict = {k: v for k, v in [("retail_store", ret_delay), ("distributor", dist_delay), ("factory", fac_delay)] if v > 0}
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
        enable_custom_pol = st.checkbox("Include custom policy in scorecard", value=False, disabled=bot_locked)
        custom_policy_cfg = None
        if enable_custom_pol and not bot_locked:
            c_alpha = st.slider("Order smoothing alpha", 0.08, 0.45, 0.16, 0.02, help="Higher -> faster reaction, higher Bullwhip; Lower -> steadier factory orders.")
            c_z = st.slider("Safety stock z-score", 1.00, 2.58, 1.80, 0.05, help="Higher -> fewer lost sales, higher holding/spoilage cost.")
            c_pre = st.slider("Pre-build buffer (days)", 0.0, 6.0, 2.0, 0.5, help="Extra days of stock built ahead of disruptions.")
            c_tr = st.slider("Cross-store transfer (%)", 0, 35, 15, 5, help="Share of local shortfall covered by shifting surplus store stock.")
            c_exp = st.checkbox("Activate expedited freight", value=False, help="Cuts lead time 35–50% at ~2x shipping cost.")
            c_ot = st.checkbox("Allow factory overtime", value=True, help="Allows extra factory output at +35% labor premium.")
            custom_policy_cfg = {
                "policy_name": "Planner_Custom_Policy",
                "smoothing_alpha": c_alpha,
                "service_level_z": c_z,
                "prebuild_days": c_pre,
                "transfer_share": c_tr / 100.0,
                "expedite_transport": c_exp,
                "allow_overtime": c_ot,
                "rationale": "Custom replenishment policy tuned by planner.",
            }

    run_dash_btn = st.button("Run 4-agent simulation", type="primary", icon=":material/play_arrow:", disabled=bot_locked, width="stretch")

# === PAGE 2: FORECAST REALITY & MODEL HEALTH ===
if active_page == "Forecast Reality & Model Health":
    scope_txt = ", ".join(f"{k}={v}" for k, v in selected_scope.items()) if selected_scope else "All 10 Stores & 140 Products"
    st.subheader(f":material/monitoring: Forecast Reality & Model Health — {scope_txt}")

    wk_drift_df, health = compute_weekly_accuracy_and_drift(feed_df, scope=selected_scope)
    feat_drift_df = compute_feature_drift_summary(filter_feed_by_scope(feed_df, selected_scope))
    art_reality_df = compute_article_reality_scorecard(feed_df, scope=selected_scope)

    if health.get("health_status") == "Healthy":
        st.success(health["health_note"], title="Model Health: Healthy", icon=":material/check_circle:")
    elif health.get("health_status") == "Watch":
        st.warning(health["health_note"], title="Model Health: Watch", icon=":material/visibility:")
    else:
        st.error(health.get("health_note", "No data."), title="Model Health: Retrain Needed", icon=":material/error:")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Live Forecast Accuracy", f"{health.get('test_avg_accuracy_pct', 0):.1f}%", f"{health.get('accuracy_drift_pts', 0):+.2f} pts vs Validation", border=True, help="Weekly volume-weighted Forecast Accuracy (100% - Weekly WMAPE).")
    m2.metric("Validation Baseline", f"{health.get('val_avg_accuracy_pct', 0):.1f}%", "Weeks 1–4 benchmark", border=True, help="Average weekly accuracy on Validation weeks.")
    m3.metric("Live Forecast Bias", f"{health.get('test_avg_bias_pct', 0):+.1f}%", "Target: within ±5%", border=True, help="Positive (+) = over-forecasting; Negative (-) = under-forecasting.")
    m4.metric("Model Health Status", health.get("health_status", "N/A"), "Auto-monitored weekly", border=True, help="Healthy (<3 pts drift & bias within ±5%), Watch, or Retrain Needed.")

    scoped_feed = filter_feed_by_scope(feed_df, selected_scope)
    daily_reality = scoped_feed.groupby("date", as_index=False)[["sales", "final_forecast", "trend_forecast_28_days"]].sum().sort_values("date")

    c1, c2 = st.columns(2)
    with c1:
        fig_real = go.Figure()
        fig_real.add_trace(go.Scatter(x=daily_reality["date"], y=daily_reality["sales"], name="Actual Customer Sales", line=dict(color=C_BLUE, width=2.4)))
        fig_real.add_trace(go.Scatter(x=daily_reality["date"], y=daily_reality["final_forecast"], name="XGBoost Forecast", line=dict(color=C_EMERALD, width=2.8)))
        fig_real.add_trace(go.Scatter(x=daily_reality["date"], y=daily_reality["trend_forecast_28_days"], name="Simple 28-Day Average", line=dict(color=C_AMBER, dash="dash")))
        st.plotly_chart(_style_light_chart(fig_real, f"Daily Forecast vs. Reality — {scope_txt}", "Daily Units"), width="stretch")

    with c2:
        if not wk_drift_df.empty:
            fig_drift = go.Figure()
            fig_drift.add_trace(go.Scatter(x=wk_drift_df["week_label"], y=wk_drift_df["forecast_accuracy_pct"], name="XGBoost Accuracy (%)", mode="lines+markers", line=dict(color=C_EMERALD, width=3)))
            fig_drift.add_trace(go.Scatter(x=wk_drift_df["week_label"], y=wk_drift_df["trend_accuracy_pct"], name="Simple 28-Day Average (%)", mode="lines+markers", line=dict(color=C_AMBER, dash="dash")))
            st.plotly_chart(_style_light_chart(fig_drift, "8-Week Accuracy Drift Monitor (Val W1–4 vs. Live W5–8)", "Forecast Accuracy (%)"), width="stretch")

    # 4-Quadrant Article Attention Matrix
    if not art_reality_df.empty and len(art_reality_df) > 1:
        st.subheader(":material/crisis_alert: Article Attention Matrix (Actual Demand vs. Forecast Accuracy)")
        acc_target = 65.0 if selected_scope.get("store_id") else 75.0
        demand_med = float(art_reality_df["actual_28d_units"].median())
        plot_art = art_reality_df.copy()

        def _quad(row):
            hd = row["actual_28d_units"] >= demand_med
            ha = row["forecast_accuracy_pct"] >= acc_target
            if hd and not ha:
                return "High Demand · Low Accuracy (Immediate Attention)"
            if hd and ha:
                return "High Demand · High Accuracy (Star Performers)"
            if not hd and not ha:
                return "Low Demand · Low Accuracy (Monitor / Long-Tail)"
            return "Low Demand · High Accuracy (Stable Low-Volume)"

        plot_art["quadrant"] = plot_art.apply(_quad, axis=1)
        fig_quad = px.scatter(
            plot_art,
            x="actual_28d_units",
            y="forecast_accuracy_pct",
            color="quadrant",
            color_discrete_map={
                "High Demand · Low Accuracy (Immediate Attention)": C_RED,
                "High Demand · High Accuracy (Star Performers)": C_EMERALD,
                "Low Demand · Low Accuracy (Monitor / Long-Tail)": C_AMBER,
                "Low Demand · High Accuracy (Stable Low-Volume)": C_BLUE,
            },
            hover_data=["item_id", "dept_id", "forecast_28d_units", "forecast_bias_pct", "tracking_status"],
            labels={"actual_28d_units": "Actual 28-Day Demand (Units)", "forecast_accuracy_pct": "Forecast Accuracy (%)", "quadrant": "Action Quadrant"},
        )
        fig_quad.update_traces(marker=dict(size=11, opacity=0.88, line=dict(width=1.2, color="#FFFFFF")))
        fig_quad.add_vline(x=demand_med, line_dash="dash", line_color=C_SLATE, annotation_text="Median Demand")
        fig_quad.add_hline(y=acc_target, line_dash="dash", line_color=C_RED, annotation_text=f"Benchmark ({acc_target:.0f}%)")
        st.plotly_chart(
            _style_light_chart(fig_quad, f"Each Dot = 1 Article (Target = {acc_target:.0f}% | Median = {demand_med:.0f} units)", "Forecast Accuracy (%)", height=470),
            width="stretch",
        )

        urgent = plot_art[plot_art["quadrant"] == "High Demand · Low Accuracy (Immediate Attention)"].sort_values("actual_28d_units", ascending=False)
        if not urgent.empty:
            st.warning(
                f"**{len(urgent)} high-demand articles** sit below {acc_target:.0f}% accuracy and need immediate focus: `{', '.join(urgent['item_id'].head(8).tolist())}`",
                title="Immediate Attention Articles",
                icon=":material/priority_high:",
            )
        else:
            st.success(f"Every high-demand article meets or exceeds the {acc_target:.0f}% accuracy target!", title="All High-Demand SKUs Healthy", icon=":material/check_circle:")

    col_d1, col_d2 = st.columns([1.0, 1.4])
    with col_d1:
        st.subheader("Data & Signal Stability")
        st.dataframe(feat_drift_df, width="stretch", hide_index=True)
    with col_d2:
        st.subheader("Article Forecast vs. Reality Scorecard")
        st.dataframe(art_reality_df, width="stretch", hide_index=True)
    st.stop()

def _execute_with_live_agent_steps(
    mode: str,
    feed_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    sc_config: dict,
    selected_llm_model: str,
    use_llm: bool,
    horizon_days: int,
    scope: dict | None = None,
    preset_key: str | None = None,
    shock_cfg: dict | None = None,
    user_query: str | None = None,
    custom_policy: dict | None = None,
) -> dict:
    """Run Agents 1 -> 2 -> 3 -> 4 sequentially with a live step-by-step st.status timeline."""
    effective_use_llm = bool(use_llm and selected_llm_model != "offline")

    with st.status("Starting AI Control Tower...", expanded=True) as status:
        # Step 1: Guardrail + Agent 1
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
            horizon_days=horizon_days,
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

        # Step 2: Agent 2
        st.write(":material/inventory: **Agent 2 (Inventory & Planning):** Designing product-aware procurement & factory playbooks...")
        candidates = generate_candidate_policies(
            demand_brief, sc_config=sc_config, custom_policy=custom_policy
        )
        st.write(f":material/check_circle: **Agent 2 Done:** Generated **{len(candidates)}** playbooks for `{demand_brief['scope_meta']['dominant_cat']}`.")

        # Step 3: Agent 3 (4-Tier Beer Game Twin)
        st.write(f":material/science: **Agent 3 (4-Tier Beer Game Digital Twin):** Stress-testing Mode A vs. all {len(candidates)} playbooks over {horizon_days} days...")
        sim_result = run_simulation_agent(
            demand_brief,
            candidates,
            sc_config=sc_config,
            enable_llm_fallback=effective_use_llm,
            enable_llm_summary=False,
        )
        fb_note = f" (Fallback triggered: `{sim_result['fallback_source']}`)" if sim_result["fallback_triggered"] else ""
        st.write(
            f":material/check_circle: **Agent 3 Done:** Winner `{sim_result['best_policy_name']}` "
            f"(`{sim_result['best_mode_b_kpis']['decision_tier']}`, Bullwhip `{sim_result['best_mode_b_kpis']['factory_bullwhip']:.2f}x`){fb_note}."
        )

        # Step 4: Agent 4 (Coordinating Advisor)
        st.write(f":material/verified: **Agent 4 (Executive Advisor · `{selected_llm_model}`):** Writing plain-language P&L & action plan...")
        coordination = run_coordinating_agent(
            demand_brief,
            sim_result,
            use_llm_memo=effective_use_llm,
            llm_model=selected_llm_model,
        )
        surging_tbl = run_surging_articles_batch(
            demand_brief, feed_df=feed_df, risk_df=risk_df, sc_config=sc_config, top_n=8
        )
        st.write(f":material/check_circle: **Agent 4 Done:** Executive brief ready (`{coordination['memo_source']}`).")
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
if run_dash_btn or st.session_state["exec_ct_result"] is None:
    st.session_state["exec_ct_result"] = _execute_with_live_agent_steps(
        mode="dashboard",
        feed_df=feed_df,
        risk_df=risk_df,
        sc_config=sc_config,
        selected_llm_model=selected_llm_model,
        use_llm=use_llm,
        horizon_days=sim_horizon_days,
        scope=selected_scope,
        preset_key=selected_preset if not customize_shock else None,
        shock_cfg=custom_shock_cfg,
        custom_policy=custom_policy_cfg,
    )

# Floating Bottom-Right AI Copilot Popover Bubble (E-Commerce Style)
with st.popover(":material/smart_toy: AI Copilot (EN / DE)", key="copilot_bubble"):
    st.markdown("##### :material/smart_toy: Bullwhip AI Copilot")
    st.caption("Ask in English or German—valid scenarios automatically recalculate and update the dashboard.")

    # Quick 1-click demo chips
    q_c1, q_c2, q_c3 = st.columns(3)
    quick_q = None
    if q_c1.button("EN · CA_3 +30%", width="stretch", key="chip_en"):
        quick_q = "What happens if demand for FOODS_3 in CA_3 jumps 30% for the next 14 days while our factory has a 10 day delivery delay?"
    if q_c2.button("DE · CA_3 +30%", width="stretch", key="chip_de"):
        quick_q = "Was passiert, wenn die Nachfrage für FOODS_3 in der Filiale CA_3 für die nächsten 14 Tage um 30% steigt und unser Werk 10 Tage Lieferverzögerung hat?"
    if q_c3.button("Snow · WI", width="stretch", key="chip_snow"):
        quick_q = "Heavy snow warning in Wisconsin for FOODS next week — how should we protect fill rate and suppress Bullwhip?"

    # Scrollable multi-turn conversation history
    chat_box = st.container(height=300, border=True)
    with chat_box:
        for msg in st.session_state["exec_chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Multi-turn input form inside the popover
    with st.form("copilot_chat_form", clear_on_submit=True):
        f_col1, f_col2 = st.columns([4.2, 1.0], vertical_alignment="bottom")
        typed_q = f_col1.text_input(
            "Your supply chain question",
            placeholder="e.g., Check FOODS_3 in CA_3 +30% 14d + 10d delay...",
            label_visibility="collapsed",
        )
        send_clicked = f_col2.form_submit_button("Send", type="primary", width="stretch")

    incoming_q = quick_q or (typed_q.strip() if send_clicked and typed_q.strip() else None)
    if incoming_q:
        st.session_state["exec_chat_history"].append({"role": "user", "content": incoming_q})
        chat_res = _execute_with_live_agent_steps(
            mode="chatbot",
            feed_df=feed_df,
            risk_df=risk_df,
            sc_config=sc_config,
            selected_llm_model=selected_llm_model,
            use_llm=use_llm,
            horizon_days=sim_horizon_days,
            user_query=incoming_q,
            custom_policy=custom_policy_cfg,
        )
        if chat_res.get("guardrail_blocked"):
            reply = f":material/gpp_bad: **Blocked by Safety Guardrail ({chat_res.get('guardrail_category')}):** {chat_res.get('guardrail_reason')}"
        elif chat_res.get("entity_not_found"):
            reply = f":material/search_off: **Not Found in Dataset (Stopped at Agent 1):** {chat_res.get('entity_error_message')}"
        else:
            # Valid run -> activate Bot Mode (locks sidebar hard filters) & update live dashboard!
            st.session_state["exec_bot_mode"] = True
            st.session_state["exec_ct_result"] = chat_res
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
        st.session_state["exec_chat_history"].append({"role": "assistant", "content": reply})
        st.rerun()

res = st.session_state["exec_ct_result"]
if res is None:
    st.stop()

if res.get("guardrail_blocked"):
    st.error(
        f"{res.get('guardrail_reason', 'Request blocked by safety guardrail.')}\n\n"
        f"**Category:** `{res.get('guardrail_category', 'policy_violation')}` — Please ask a supply-chain "
        "forecasting, inventory, or disruption question (in English or German).",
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
active_days = int(brief["scope_meta"].get("num_days", 56))
scope_label = ", ".join(f"{k}={v}" for k, v in brief["scope"].items()) if brief["scope"] else "All 10 Stores & 140 Products"

if brief["needs_clarification"]:
    st.warning(
        f"{brief['clarification_note']} Showing bounded sensitivity sweep across {brief['sensitivity_delay_range']} delay days in P&L & Trade-Offs.",
        title="Clarification Recommended — Vague Disruption Duration",
        icon=":material/warning:",
    )

# === Visible Active Mode & Scope Strip (Clearly Shows Bot Selections on Screen!) ===
is_bot_active = bool(st.session_state.get("exec_bot_mode", False))
scope_dict = brief.get("scope") or {}
scope_pills = [
    f"**Category:** `{scope_dict.get('cat_id', 'ALL')}`",
    f"**Department:** `{scope_dict.get('dept_id', 'ALL')}`",
    f"**State:** `{scope_dict.get('state_id', 'ALL')}`",
    f"**Store:** `{scope_dict.get('store_id', 'ALL')}`",
    f"**Article:** `{scope_dict.get('item_id', 'ALL')}`",
]
shock_mult = float(brief["shock_cfg"].get("demand_multiplier", 1.0))
shock_delays = brief["shock_cfg"].get("tier_lead_time_delays") or {}
delay_txt = ", ".join(f"{k.replace('_', ' ').title()}: +{v}d" for k, v in shock_delays.items()) if shock_delays else "None"

if is_bot_active:
    st.info(
        f"**Active Bot Selection:**  " + "  ·  ".join(scope_pills) + "\n\n"
        f"**Scenario:** `{brief['shock_cfg']['label']}`  ·  **Demand Factor:** `{shock_mult:.2f}x`  ·  **Delays:** `{delay_txt}`  ·  **Horizon:** `{active_days} days`",
        title="AI Copilot Bot Mode Active (Manual Sidebar Filters Deactivated)",
        icon=":material/smart_toy:",
    )
else:
    st.caption(
        ":material/tune: **Manual Dashboard Mode:**  " + "  ·  ".join(scope_pills)
        + f"  ·  **Scenario:** `{brief['shock_cfg']['label']}` (`{active_days}d`)"
    )

# === Live 4-Agent Pipeline Strip ===
a1, a2, a3, a4 = st.columns(4)
with a1:
    with st.container(border=True):
        st.caption(":material/radar: **1. Demand & Signal**")
        st.markdown(f"`{brief['parser_source']}` · **{brief['forecast_diagnostics'].get('surging_articles_count', 0)}** surging SKUs")
with a2:
    with st.container(border=True):
        st.caption(":material/inventory: **2. Inventory & Planning**")
        st.markdown(f"**{len(res['candidate_policies'])}** dynamic policies · `{brief['scope_meta']['dominant_cat']}`")
with a3:
    with st.container(border=True):
        st.caption(":material/science: **3. Beer Game Twin**")
        st.markdown(f"**{active_days}d** 4-tier run · Fallback: `{'Yes' if sim['fallback_triggered'] else 'No'}`")
with a4:
    with st.container(border=True):
        st.caption(":material/verified: **4. Executive Advisor**")
        st.markdown(f"`{coord['memo_source']}` · **{mb['decision_tier']}**")

# === 4 Executive Tabs ===
tab_exec, tab_pnl, tab_twin, tab_forecast = st.tabs(
    [
        ":material/dashboard: Executive Control Tower",
        ":material/compare_arrows: P&L & Policy Trade-Offs",
        ":material/inventory_2: 4-Tier Beer Game Digital Twin",
        ":material/insights: Phase 1 Forecasting Summary",
    ]
)

with tab_exec:
    # Compute Forecast Demand KPI & Demand Increase (%) vs. 28-Day Baseline
    trace_b_df = sim["best_mode_b_trace"]
    total_fc_units = float(trace_b_df["shared_forecast"].sum())
    baseline_total_units = float(brief["daily_demand_df"]["trend_baseline"].sum())
    fc_change_pct = ((total_fc_units - baseline_total_units) / baseline_total_units * 100.0) if baseline_total_units > 0 else 0.0
    shock_pct_note = f"{fc_change_pct:+.1f}% vs baseline"

    k0, k1, k2, k3, k4, k5 = st.columns(6)
    k0.metric(
        f"Forecast Demand ({active_days}d)",
        f"{total_fc_units:,.0f} u",
        shock_pct_note,
        border=True,
        help="Total XGBoost forecasted customer demand over the active simulation horizon and % change vs. the historical 28-day baseline trend.",
    )
    k1.metric("Factory Bullwhip", f"{mb['factory_bullwhip']:.2f}x", f"{-mb['bullwhip_reduction_pct']:+.1f}% vs Mode A", delta_color="inverse", border=True, help="Factory order volatility vs. customer demand. Closer to 1.0x or lower = calm factory.")
    k2.metric("Customer Fill Rate", f"{mb['fill_rate_pct']:.1f}%", f"{mb['fill_rate_gain_pts']:+.1f} pts vs Mode A", border=True, help="Share of customer demand fulfilled on-shelf without lost sales.")
    k3.metric("SC Cost Saved", f"${mb['sc_cost_savings_usd']:,.2f}", f"Mode B: ${mb['total_sc_cost_usd']:,.2f}", border=True, help="Total savings across holding, spoilage, shipping, transfers, overtime & backorders.")
    k4.metric(f"Net Profit ({active_days}d)", f"${mb['net_profit_usd']:,.2f}", f"${mb['net_profit_gain_usd']:+,.2f} vs Mode A", border=True, help="Revenue minus product cost and all supply chain operating costs.")
    k5.metric("Net Margin", f"{mb['net_profit_margin_pct']:.2f}%", f"{mb['margin_delta_pts']:+.2f} pts vs Mode A", border=True, help="Percentage of revenue kept as net profit.")

    left_c, right_c = st.columns([1.35, 1.0])
    with left_c:
        with st.container(border=True):
            st.subheader(":material/assignment_turned_in: Executive S&OP Decision Brief")
            st.markdown(coord["executive_memo"])
    with right_c:
        proc = coord["procurement_adjustments"]
        prod = coord["production_adjustments"]
        with st.container(border=True):
            st.subheader(":material/local_shipping: Purchasing Plan (Stores & Warehouses)")
            st.markdown(
                f"- **Store Order Target:** `{proc['retail_avg_daily_order_units']:.1f}` units/day\n"
                f"- **Warehouse Order Target:** `{proc['warehouse_avg_daily_order_units']:.1f}` units/day (**-{proc['warehouse_peak_order_reduction_pct']:.1f}%** peak spike)\n"
                f"- **Early Safety Cushion:** `{proc['prebuild_days']:.1f}d` pre-build · `{proc['cross_store_transfer_share_pct']:.0f}%` store transfer cap\n"
                f"- **Shipping Mode:** `{'Rush / Expedited' if proc['expedite_transport_enabled'] else 'Standard Low-Cost'}`"
            )
        with st.container(border=True):
            st.subheader(":material/factory: Production Plan (Factory)")
            st.markdown(
                f"- **Steady Daily Output:** **`{prod['factory_avg_daily_production_units']:.1f}` units/day**\n"
                f"- **Peak Spike Cut:** `{prod['factory_peak_order_mode_a_units']:.1f}` → **`{prod['factory_peak_order_mode_b_units']:.1f}` units/day (-{prod['factory_peak_order_reduction_pct']:.1f}%)**\n"
                f"- **Overtime Spend:** `${prod['overtime_cost_mode_a_usd']:,.2f}` → **`${prod['overtime_cost_mode_b_usd']:,.2f}`**"
            )

    st.plotly_chart(
        _build_bullwhip_wave_chart(sim["mode_a_trace"], sim["best_mode_b_trace"], sim["best_policy_name"], brief["shock_cfg"]),
        width="stretch",
    )

    surging_tbl = res.get("surging_articles_table")
    st.subheader(":material/trending_up: Forecast-Driven Surging Articles Action Table")
    st.caption(f"Auto-detected from our XGBoost model inside `{scope_label}` and simulated individually through the 4-Tier Beer Game Twin.")
    if surging_tbl is not None and not surging_tbl.empty:
        st.dataframe(surging_tbl, width="stretch", hide_index=True)

with tab_pnl:
    st.subheader("3-Tier Executive Priority & P&L Trade-Offs")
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
                        f"- **Fill Rate:** `{t_kpi['fill_rate_pct']:.1f}%` (Lost: `${t_kpi['lost_revenue_usd']:,.2f}`)\n"
                        f"- **Supply Chain Cost:** `${t_kpi['total_sc_cost_usd']:,.2f}`\n"
                        f"- **Net Profit:** **`${t_kpi['net_profit_usd']:,.2f}`** (`{t_kpi['net_profit_margin_pct']:.2f}%` margin)"
                    )

    st.plotly_chart(_build_cost_breakdown_chart(ma, mb), width="stretch")

    st.subheader("Full Policy Simulation Scorecard")
    cols_show = ["policy_name", "decision_tier", "factory_bullwhip", "fill_rate_pct", "gross_revenue_usd", "lost_revenue_usd", "total_sc_cost_usd", "net_profit_usd", "net_profit_margin_pct"]
    st.dataframe(sim["scorecard_df"][cols_show], width="stretch", hide_index=True)

    if sim["sensitivity_sweep"]:
        st.subheader("Bounded Delay Sensitivity Sweep (Anti-Hallucination Range)")
        st.dataframe(pd.DataFrame(sim["sensitivity_sweep"]), width="stretch", hide_index=True)

with tab_twin:
    st.caption(
        "Powered by our upgraded **4-Tier Asymmetric Beer Game Simulation** (`src/digital_twin.py` + `supply_chain_config.json`): "
        "orders flow upstream (**Retail Store → Regional Warehouse → Distributor → Factory**) while shipments flow downstream with asymmetric lead times, capacities, spoilage, and overtime."
    )
    st.plotly_chart(_build_bullwhip_ladder_chart(ma, mb), width="stretch")

    tier_labels = {t: sc_config["tiers"][t]["label"] for t in TIER_ORDER}
    sel_tier = st.segmented_control("Inspect Beer Game tier", options=TIER_ORDER, default="factory", format_func=lambda t: tier_labels[t])
    if sel_tier:
        st.plotly_chart(_build_tier_deep_dive_chart(sim["mode_a_trace"], sim["best_mode_b_trace"], sel_tier, tier_labels[sel_tier]), width="stretch")

with tab_forecast:
    st.subheader("Phase 1 — Volume-Weighted Forecast Accuracy Summary (28-Day Unseen Test)")
    if "overall" in phase1_tables:
        ov = phase1_tables["overall"].iloc[0]
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Warehouse Weekly Accuracy", f"{100 - ov['network_weekly_wmape_pct']:.1f}%", "Beats 75–85% industry standard", border=True)
        f2.metric("Store-SKU Weekly Accuracy", f"{100 - ov['pooled_weekly_wmape_pct']:.1f}%", f"+{ov['weekly_wmape_improvement_pts']:.2f} pts vs 28d trend", border=True)
        f3.metric("Forecast Bias", f"{ov['forecast_bias_pct']:+.2f}%", "Healthy within ±5%", border=True)
        f4.metric("28-Day Forecast Volume", f"{ov['forecast_units']:,.0f}", f"Actual: {ov['actual_units']:,.0f} units", border=True)

    if "by_dept" in phase1_tables:
        d_tbl = phase1_tables["by_dept"].copy()
        d_tbl["Warehouse Accuracy (%)"] = (100.0 - d_tbl["network_weekly_wmape_pct"]).round(1)
        d_tbl["Store-SKU Accuracy (%)"] = (100.0 - d_tbl["pooled_weekly_wmape_pct"]).round(1)
        st.dataframe(
            d_tbl[["dept_id", "actual_units", "forecast_units", "forecast_bias_pct", "Warehouse Accuracy (%)", "Store-SKU Accuracy (%)"]],
            width="stretch",
            hide_index=True,
        )
