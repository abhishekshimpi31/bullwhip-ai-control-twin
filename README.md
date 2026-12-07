# bullwhip-ai-control-twin

> **Status:** Living document — updated incrementally as each module and phase is completed.

## 1. Business Problem Statement

In multi-tier supply chains, small fluctuations in end-customer demand trigger increasingly amplified swings in orders, inventory, and production upstream — known as the **Bullwhip Effect**. Because each tier (Retail Store → Regional Warehouse/Wholesaler → Manufacturer/Factory) operates in a silo and reacts only to orders from the tier directly below it, a modest +10% customer demand bump can escalate into +30% retail orders, +60% wholesale orders, and +100% factory production surges.

When demand normalizes, every tier is left with excess stock, inflated holding costs, order freezes, and severe operational instability. Traditional reactive replenishment cannot distinguish genuine demand shifts from temporary noise or supply disruptions.

## 2. Technical Solution

We are building an AI-powered **Demand Forecasting, Digital Twin, and Multi-Agent Supply Chain Control System** across three phases:

1. **Phase 1 — Data Ingestion, EDA & Demand Forecasting:**
   - Process real-world retail time-series data in **PySpark** and train a **`SparkXGBRegressor`** forecasting pipeline with calendar, event/SNAP, pricing, trend/residual, and multi-horizon lag features.
2. **Phase 2 — Asymmetric Digital Twin & Multi-Agent System:**
   - Feed actual demand and ML forecasts into a **4-tier Beer Game Digital Twin** (with tier-specific holding costs, capacities, lead times, and disruption shocks) to generate operational supply-chain metrics (`inventory`, `orders`, `backorders`, `holding_cost`, `stockout_cost`).
   - Deploy **4 collaborating AI agents** (**Demand & Signal**, **Inventory & Planning**, **Simulation**, and **Coordinating**) to share a single demand forecast across all tiers, smooth replenishment, optimize dynamic safety stock, and test what-if disruption scenarios before placing orders.
3. **Phase 3 — Interactive Control Tower Dashboard:**
   - Build a **Streamlit** dashboard comparing **Mode A (Traditional Siloed)** vs. **Mode B (AI-Agent Coordinated)** side by side across order volatility, holding/stockout costs, service levels, and disruption resilience.

## 3. Dataset & Scope

### Data Source: Kaggle M5 Forecasting (Walmart Retail)
We use real-world US retail sales data from the **Kaggle M5** dataset instead of synthetic demand data to ensure realistic seasonality, promotions/events, and post-event troughs.

- **Local Raw Data Path (Not Tracked in Git):** Place the Kaggle M5 CSV files in `data/rawdata/`:
  - `data/rawdata/sales_train_evaluation.csv` *(primary sales file used)*
  - `data/rawdata/calendar.csv`
  - `data/rawdata/sell_prices.csv`
- **Time Horizon:** 1,941 daily periods (`2011-01-29` to `2016-05-22`).
- **Full Hierarchy:** 3 States (`CA`, `TX`, `WI`) → 10 Stores → 3 Categories (`FOODS`, `HOUSEHOLD`, `HOBBIES`) → 7 Departments (`FOODS_1–3`, `HOUSEHOLD_1–2`, `HOBBIES_1–2`) → 3,049 unique items (30,490 store-item series; ~59M daily rows).
- **Calendar Rule:** US calendar and Sunday sales are kept intact (Sundays are key weekend retail peak days).

### Development Subset Scope & Percentile Sampling Logic
To develop, iterate, and train smoothly on local hardware (**16 GB RAM, 4 GB CUDA GPU**) before scaling to full mode, we define a representative development subset:

- **Scope:** All **10 stores** × **3 categories** × **7 departments** × **20 unique items per department** = **140 unique items** (**1,400 store-item series**, **~2.7M daily rows**).
- **Percentile-Based Stratified Sampling Logic (`seed=42`):**
  1. Aggregate total historical unit sales per unique `item_id` within each of the 7 departments (`dept_id`).
  2. Partition items within each department into **4 equal-frequency volume quartiles** based on sales-volume percentiles:
     - **Q1 (0th–25th percentile):** Slow-moving SKUs
     - **Q2 (25th–50th percentile):** Low-to-medium moving SKUs
     - **Q3 (50th–75th percentile):** Medium-to-fast moving SKUs
     - **Q4 (75th–100th percentile):** Fast-moving / high-volume SKUs
  3. Randomly sample **5 unique items from each quartile** per department using a fixed random seed (`seed=42`), producing **20 items per department** (140 items total) across all 10 stores.
  4. This guarantees balanced representation of slow-, medium-, and fast-moving products across every department and store without introducing volume bias.

## 4. Environment & Dependencies

This project runs on the local Python 3.11 virtual environment **`bullwhipproject`** (`C:\Users\DELL\Python_enviroment\bullwhipproject`).

```powershell
# Activate environment (PowerShell)
C:\Users\DELL\Python_enviroment\bullwhipproject\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Launch the interactive AI Control Twin dashboard
streamlit run app.py
```

## 5. Project Progress
- [x] Project blueprint, root `config.py`, `.env`, `.gitignore`, `requirements.txt`, and modular `src/` layout initialized
- [x] Phase 1: `src/demand_forecasting/data_loader.py` — Built `m5_full_merged.parquet` (59,181,090 rows, partitioned by `dept_id`) and `m5_working_subset.parquet` (2,717,400 rows, 140 items × 10 stores, 4-quartile stratified with `seed=42`)
- [x] Phase 1: `src/demand_forecasting/eda/dq_checks.py` — Verified working subset DQ (0 missing dates, 0 dtype/domain issues, NULL/blank profile, per-article sales & price fluctuation stats)
- [x] Phase 1: `src/demand_forecasting/eda/eda.py` — Completed 14 EDA analyses (16 tables in `outputs/eda_csv/` & `outputs/eda_export/` + 16 `.png` plots in `outputs/eda_plots/`)
- [x] Phase 1: `src/demand_forecasting/feature_engineering/features.py` — Chronological Train/Val/Test split + leakage-free Train features (`2,122,022` rows × `52` cols, including `event_name`, `event_in_10_days`, trend/residuals, lags, and Train-fitted `StringIndexer`)
- [x] Phase 1: `src/demand_forecasting/model_training/train_model.py` & `evaluate_model.py` — Trained CUDA `XGB_Lean_Model` (**32.15%** store-SKU Weekly WMAPE vs `36.72%` trend, **13.76%** Network Weekly WMAPE, **-1.99%** Forecast Bias) & exported 56-day `digital_twin_demand_feed.parquet` + `sku_risk_profile.parquet` for Phase 2
- [x] Phase 2: `supply_chain_config.json` & `src/digital_twin.py` — Built 4-tier asymmetric Beer Game Digital Twin with full P&L, Bullwhip Ratios, spoilage, overtime, transfers, and 3-tier priority classification (verified Mode A vs. Mode B across 3 scenarios)
- [x] Phase 2: `src/agents/` & `src/prompts/` — Built all 4 dual-mode AI Agents (`demand_signal_agent`, `inventory_planning_agent`, `simulation_agent`, `coordinating_agent`) + `llm_client.py` (Google AI Studio `gemini-3.5-flash-lite` + deterministic fallback) and verified end-to-end `run_control_tower(...)`
- [x] Phase 3: `app.py` — Built and verified interactive dual-mode Streamlit Control Tower dashboard (Dashboard controls + Gemini Chatbot, Mode A vs. Mode B Bullwhip & P&L charts, 4-tier deep dive, and Phase 1 forecast accuracy)
