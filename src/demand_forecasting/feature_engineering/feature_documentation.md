# Feature Engineering & Target Variable Documentation

**Module:** `src/demand_forecasting/feature_engineering/features.py`  
**Config:** `config.py`  
**Output Dataset:** `data/processed/train_features.parquet` (`2,122,022` rows × `52` columns, partitioned by `dept_id`)  
**Saved Encoder:** `models/feature_string_indexer` *(fit strictly on Train)*

---

## 1. Leakage-Prevention & Split Protocol

Before any feature or encoder is computed, `m5_working_subset.parquet` (`2,717,400` rows, `2011-01-29` → `2016-05-22`) is split chronologically:

| Split | Date Range | Days | Raw Rows | Purpose |
| :--- | :--- | ---: | ---: | :--- |
| **Train** | `2011-01-29` → `2016-03-27` | 1,885 | 2,639,000 | Feature engineering, `StringIndexer` fitting, model training |
| **Validation** | `2016-03-28` → `2016-04-24` | 28 | 39,200 | Hyperparameter tuning & Full vs. Lean feature selection |
| **Test** | `2016-04-25` → `2016-05-22` | 28 | 39,200 | Unseen final forecast accuracy (WMAPE / RMSE) & Digital Twin feed |

**Train-only row cleaning:**
1. Dropped `515,578` pre-launch rows where `sell_price IS NULL` (verified in EDA #12 to have **100% zero sales**) so pre-launch inactivity does not bias 28-day trends or residuals.
2. Dropped `1,400` initial active-day rows (1 per store-item series) where `residuals IS NULL` because no prior day exists to compute the causal 28-day baseline.

---

## 2. Target Variable (`y`) & Forecast Reconstruction

Mirroring `EDA.ipynb` (Cells 37–38) and `Model Training.ipynb` (Cells 12 & 17), we use **trend-residual decomposition** rather than predicting raw `sales` directly:

| Column | Formula / Window | Role & Why It Helps |
| :--- | :--- | :--- |
| `trend_forecast_28_days` | `AVG(sales)` over `Window.partitionBy(store_id, item_id).orderBy(date).rowsBetween(-28, -1)` | **Causal baseline level** for each SKU at each store. Captures slow-moving demand drift and removes scale differences between slow (Q1) and fast (Q4) movers. Strictly uses past 28 days (`-28` to `-1`), never today (`0`). |
| **`residuals` (`y` target)** | `sales - trend_forecast_28_days` | **Target variable `y` for XGBoost.** Measures how much today's actual demand deviated above or below the recent 28-day trend. Focusing tree splits on residuals makes the model far sharper at learning calendar spikes, SNAP surges, events, and price shifts. |

**Final Unit Demand Forecast Reconstruction (at inference time):**
$$\text{final\_forecast} = \max\bigl(0,\; \text{trend\_forecast\_28\_days} + \widehat{\text{residuals}}\bigr)$$

---

## 3. Feature Catalog

### A. Rolling Residual Momentum (Noise Smoothing)
All rolling windows are strictly **causal** (`rowsBetween(-k, -1)` per `(store_id, item_id)` ordered by `date`):

| Feature | Calculation | Information Provided to the Model |
| :--- | :--- | :--- |
| `residuals_3_days` | `AVG(residuals)` over past 3 days (`-3..-1`) | Short-term demand acceleration or immediate post-spike cooldown (critical for avoiding Bullwhip overreaction). |
| `residuals_7_days` | `AVG(residuals)` over past 7 days (`-7..-1`) | One-week smoothed momentum, filtering out single-day random noise. |
| `residuals_14_days` | `AVG(residuals)` over past 14 days (`-14..-1`) | Bi-weekly demand shift indicator (captures sustained demand increases vs. 1-week blips). |
| `residuals_28_days` | `AVG(residuals)` over past 28 days (`-28..-1`) | Monthly residual drift—signals whether the 28-day baseline itself is lagging behind an upward or downward demand regime change. |

### B. Item-Level Residual Lags (Seasonality & Memory)
Computed via `LAG(residuals, k)` per `(store_id, item_id)` ordered by `date`:

| Feature | Calculation | Information Provided to the Model |
| :--- | :--- | :--- |
| `residuals_7_days_lag` | Residual exactly 7 days ago | Same-weekday demand pattern from last week (e.g., last Saturday's rush). |
| `residuals_14_days_lag` | Residual exactly 14 days ago | Bi-weekly payday / shopping cycle echo. |
| `residuals_28_days_lag` | Residual exactly 28 days ago | Monthly cycle echo (aligns with 4-week retail & SNAP cycles). |
| `residuals_182_days_lag` | Residual 182 days ago (~6 months) | Opposite-season contrast (summer vs. winter demand shift). |
| `residuals_364_days_lag` | Residual 364 days ago (52 weeks) | Exact same weekday one year ago—captures annual seasonality without weekday drift. |

### C. Category-Level Sales Lags (Store Halo Effect — Leakage-Free)
Computed by aggregating daily total units per `(date, store_id, cat_id)`, taking `LAG(category_sales, k)` per `(store_id, cat_id)`, and **dropping same-day `category_sales`** before joining back:

| Feature | Calculation | Information Provided to the Model |
| :--- | :--- | :--- |
| `cat_sales_7d_lag` | Total category units in the store 7 days ago | Recent store foot-traffic & category-wide demand pulse (stabilizes forecasts for intermittent/lumpy SKUs whose own history has many zeros). |
| `cat_sales_14d_lag` | Total category units in the store 14 days ago | Bi-weekly category demand level. |
| `cat_sales_28d_lag` | Total category units in the store 28 days ago | Monthly store-category baseline pulse. |
| `cat_sales_182d_lag` | Total category units in the store 182 days ago | Half-year seasonal store-category volume. |
| `cat_sales_364d_lag` | Total category units in the store 364 days ago | Prior-year same-weekday category demand (captures annual retail waves at store level). |

### D. Calendar & Time Features (US Calendar Intact)
Derived from `date` (Sunday sales and US holidays are preserved, never zeroed out):

| Feature | Calculation | Information Provided to the Model |
| :--- | :--- | :--- |
| `year` | `YEAR(date)` | Long-term multi-year growth / inflation / store maturity trend. |
| `month` | `MONTH(date)` (`1..12`) | Monthly seasonality (back-to-school, summer, Q4 holidays). |
| `week` | `WEEKOFYEAR(date)` (`1..53`) | Fine-grained annual calendar position. |
| `day` | `DAYOFMONTH(date)` (`1..31`) | Paycheck & beginning-of-month vs. end-of-month spending patterns. |
| `day_of_week` | `DAYOFWEEK(date)` (`1=Sun..7=Sat`) | Strong US retail weekend peak vs. mid-week trough pattern. |
| `quarter` | `QUARTER(date)` (`1..4`) | Macro quarterly retail seasonality. |

### E. Event, Holiday & SNAP Features
Built at the distinct calendar level (`date`) and broadcast-joined to all articles:

| Feature | Calculation | Information Provided to the Model |
| :--- | :--- | :--- |
| `event_name` | `COALESCE(event_name_1, 'No_Event')` | Clean single text column identifying the exact US event (e.g., `Easter`, `SuperBowl`, `Thanksgiving`) or `No_Event` (31 distinct values in Train). |
| `event_name_index` | `StringIndexer` on `event_name` (fit on Train, `handleInvalid='keep'`) | Numeric categorical encoding allowing XGBoost to learn event-specific demand lifts or store closures (e.g., Christmas drop vs. SuperBowl spike). |
| `is_event` | `1` if `event_name_1 IS NOT NULL`, else `0` | Binary flag separating any event day from regular shopping days. |
| `event_in_10_days` | `MAX(is_event)` over forward calendar window `rowsBetween(1, 10)` ordered by `date`, broadcast to all articles | **Pre-event stocking signal.** Flags the 10 days leading up to any event (e.g., Dec 5–14 for a Dec 15 event; consecutive events follow the same rule). Captures pre-holiday pantry loading—a major Bullwhip trigger. |
| `snap_active` | State-matched `snap_CA` / `snap_TX` / `snap_WI` (`0` or `1`) | Identifies days when state food-assistance benefits are disbursed (proven **+22.7% sales lift** in `FOODS` during EDA). |

### F. Pricing Features
| Feature | Calculation | Information Provided to the Model |
| :--- | :--- | :--- |
| `sell_price` | Weekly store-item price from `sell_prices.csv` | Price tier & direct price elasticity signal. |
| `price_change_pct` | `(sell_price - LAG(sell_price, 7)) / LAG(sell_price, 7)` per `(store_id, item_id)` (`0.0` if initial/unchanged) | Week-over-week price drop/increase proxy for markdowns and promotions (since M5 has no explicit `is_promo` column). |

### G. Encoded Hierarchy Categoricals
Fitted strictly on Train via `StringIndexer(handleInvalid="keep")` and saved to `models/feature_string_indexer`:

| Feature | Source Column | Information Provided to the Model |
| :--- | :--- | :--- |
| `cat_id_index` | `cat_id` (`FOODS`, `HOUSEHOLD`, `HOBBIES`) | Category-level elasticity and seasonality differences. |
| `dept_id_index` | `dept_id` (`FOODS_1..3`, `HOUSEHOLD_1..2`, `HOBBIES_1..2`) | Sub-category demand behavior (e.g., perishable vs. shelf-stable foods). |
| `store_id_index` | `store_id` (`CA_1..4`, `TX_1..3`, `WI_1..3`) | Store-specific foot traffic, demographics, and size effects. |
| `state_id_index` | `state_id` (`CA`, `TX`, `WI`) | Regional weather, local economic, and state-level behavioral patterns. |

---

## 4. Features Excluded Due to M5 Data Limitations
The following columns from the reference notebooks do not exist in Kaggle M5 and are intentionally omitted:
- `is_promo`, `discount_percent`, `discount_savings`, `7_days_to_promo`, `14_days_to_promo` *(partially proxied by `price_change_pct` and `event_in_10_days`)*
- `brand_type`, `seasonality_type`, `units_per_carton`, `is_out_of_stock`
