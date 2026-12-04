# Supply Chain & Inventory Optimization

A full-stack **data analytics** project on a simulated 150-SKU / 4-warehouse /
12-supplier retail network: 3.7 years of daily demand, inventory, and inbound
shipment history, mined with **SQL**, cleaned and forecast with **Python**, and
served through an interactive **Streamlit** dashboard.

The core question: *which SKUs are about to stock out, and how much should we
reorder, right now?* Answering it end-to-end touches the full analytics stack —
relational modeling, SQL analytics, data cleaning, time-series forecasting, and
inventory theory — which is why this project exists as a portfolio piece.

> **Headline findings** (see [`notebooks/01_eda_and_insights.ipynb`](notebooks/01_eda_and_insights.ipynb) for the full analysis):
> - **$154M** total revenue simulated across the network; an estimated **$37M** of it was lost to stockouts (**14.0%** of SKU-warehouse-days were stocked out)
> - Overseas suppliers hit **OTIF as low as ~38%**; even the best domestic suppliers rarely clear ~65% — quoted lead times are optimistic relative to actual variability
> - **Stockouts hide 18.9% of demand.** Forecasting *sales* instead of *demand* under-forecasts by **24.4%** (vs 3.8% when trained on demand) — the models here are trained on demand (`units_sold + lost_sales_units`)
> - **5-model rolling-origin backtest** (4 folds × 28 days × 291 series): Prophet and a single **global LightGBM** tie at **21.2–21.3% WAPE**, both **~28% better than the seasonal-naive baseline** (29.7%); median MASE 0.73
> - One LightGBM model across all 291 series matches 291 separately tuned Prophet fits, and its 90% quantile band covers 87.8% of actuals (Prophet: 90.9%)
> - **189 of 291** SKU-warehouse positions need reorder action today (reorder points now use forecast demand over each supplier's lead time); **66 are already stocked out**

## Architecture

```
generate_data.py  →  raw CSVs  →  SQLite (raw_*)  →  SQL analytics (sql/analysis/*.sql)
                                        │
                                        ▼
                          data_cleaning.py (nulls, outliers,
                          dedup, mixed date formats)  →  clean_* tables
                                        │
                        ┌───────────────┼────────────────┐
                        ▼                                ▼
              forecasting.py                    inventory_optimization.py
     (5-model rolling backtest,                 (safety stock, reorder point,
        bake-off per SKU x warehouse)             EOQ, ABC/XYZ, reorder alerts)
                        │                                │
                        └───────────────┬────────────────┘
                                         ▼
                     dashboard/app.py (Streamlit)  +  notebooks/ (EDA)
```

Every stage writes back into the same SQLite warehouse (`data/inventory.db`),
so SQL, Python, the notebook, and the dashboard all read from one source of
truth rather than passing files around.

## What's in each part

### The SQL part (`sql/`)
- `sql/schema/schema.sql` — raw + curated table definitions, indexed for the join patterns the analysis queries use
- `sql/analysis/01_stockout_events.sql` — pinpoints stockout events and estimates lost revenue per SKU/warehouse
- `sql/analysis/02_inventory_turnover.sql` — annualized inventory turnover ratio & days-inventory-outstanding
- `sql/analysis/03_supplier_otif.sql` — on-time-in-full supplier scorecard (shows both what raw-layer SQL can safely normalize with `TRIM`/`UPPER`, and the full metric once dates are cleaned)
- `sql/analysis/04_abc_xyz_classification.sql` — Pareto (ABC) revenue classification × demand-variability (XYZ) classification, via window functions
- `sql/analysis/05_days_of_supply.sql` — current days-of-supply vs. trailing demand, flagged against each supplier's own lead time

### The Python part (`src/`)
- `generate_data.py` — synthesizes the whole dataset (deterministic seed): category-specific seasonality, holiday spikes, an imperfect real-world reorder policy that produces genuine stockouts, and realistic supplier lead-time variability/lateness/partial fulfillment — then deliberately injects the data-quality issues below
- `data_cleaning.py` — null imputation (rolling median), IQR-based outlier capping, dedup, and multi-format date parsing (four different date string formats land in the same column, mirroring multiple upstream systems)
- `forecasting.py` — **rolling-origin backtest** of 5 models (seasonal naive, 28-day moving average, Holt-Winters, Prophet, global LightGBM with quantile intervals) on demand rather than censored sales; scored on WAPE, MASE, bias and interval coverage; each series' champion produces the 92-day forward forecast (see [Forecasting results](#forecasting-results))
- `inventory_optimization.py` — safety stock (`z · σ_demand · √lead_time`), reorder point, Economic Order Quantity, and ABC-differentiated service levels (A-items get a 97.5% service level, C-items 90%), rolled up into a reorder-alert feed

### The dashboard (`dashboard/app.py`)
Interactive Streamlit app — filter by category/warehouse; explore revenue &
stockout trends, per-SKU forecast charts with confidence bands, the model
bake-off results, a live reorder-alert table (downloadable as CSV), supplier
OTIF scorecards, and the ABC/XYZ segmentation matrix.

### Data quality, on purpose
This is a portfolio project, so the synthetic data is deliberately *not*
clean — it mirrors what actually lands in a warehouse from multiple upstream
systems: missing sensor reads, fat-finger sales spikes, duplicate rows,
negative quantities, inconsistent text casing, and four different date string
formats in the same column. The cleaning logic in `src/data_cleaning.py` (and
its equivalents in `sql/analysis/`) exists to demonstrate handling that, not
to pretend it doesn't happen.

## Quickstart

```bash
# Python 3.12+ (pinned versions)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# full pipeline: generate data -> load SQLite -> clean -> forecast -> reorder alerts
python src/run_pipeline.py          # ~10 minutes (the 5-model backtest is the slow step)
python src/run_pipeline.py --no-prophet      # ~5 minutes, drops the slowest model
python src/run_pipeline.py --skip-forecast   # skip forecasting if you just want the rest

streamlit run dashboard/app.py      # interactive dashboard
jupyter lab notebooks/01_eda_and_insights.ipynb   # or just open it — outputs are pre-baked

pytest tests/ -v                    # 25 unit tests: cleaning, inventory math, forecast metrics, no-leakage checks
```

Explore the SQL directly:
```bash
sqlite3 data/inventory.db < sql/analysis/01_stockout_events.sql
```

## Repository layout

```
sql/
  schema/schema.sql            raw + curated table DDL
  analysis/*.sql                5 analysis queries (stockouts, turnover, OTIF, ABC/XYZ, days-of-supply)
src/
  generate_data.py              synthetic data generator (deterministic)
  db_setup.py                   loads raw CSVs into SQLite
  data_cleaning.py              null/outlier/dedup/date-format cleaning
  forecasting.py                5-model rolling-origin backtest + champion forecast
  inventory_optimization.py     safety stock / reorder point / EOQ / alerts
  viz_theme.py                  shared, colorblind-safe chart palette
  run_pipeline.py                end-to-end orchestrator
dashboard/app.py                Streamlit app
notebooks/01_eda_and_insights.ipynb   EDA + findings (pre-executed)
tests/                          pytest unit tests
reports/figures/                exported chart PNGs
data/                           raw/processed CSVs + SQLite DB (generated; gitignored)
```

## Forecasting results

Rolling-origin backtest: 4 folds × 28 days × 291 SKU-warehouse series, target = demand.

| Model | WAPE | Median MASE | Bias | 90% interval coverage |
|---|---|---|---|---|
| Prophet (per series, US holidays) | **21.2%** | 0.729 | +0.5% | 90.9% |
| LightGBM (one global model) | 21.3% | **0.728** | −1.5% | 87.8% |
| Holt-Winters (damped, weekly) | 23.0% | 0.751 | −0.4% | 92.4% |
| Moving average (28 days) | 24.6% | 0.774 | −3.8% | – |
| Seasonal naive (same day last week) | 29.7% | 1.024 | −1.9% | – |

- **Champion per series** (lowest backtest WAPE): Prophet 42%, LightGBM 42%, Holt-Winters 9%,
  moving average 5%, seasonal naive 1%.
- **LightGBM's top drivers:** same day last year (`lag_364`, 65% of gain) and the most recent
  available week (`roll_mean_7`, 27%), i.e. yearly seasonality and current level.
- **Caveat:** champions are chosen on the same backtest that reports their error, so the
  per-series champion error is slightly optimistic; the per-model rows above are not.

## Why these modeling choices

- **Forecast demand, not sales.** A stocked-out day records zero or capped sales even
  though customers wanted more. Training on sales teaches a model to under-forecast exactly
  the items that stock out most, which then stock out again. Measured here: 24.4% under-forecast
  on sales vs 3.8% on demand.
- **Rolling-origin backtest, not one holdout.** Four consecutive 28-day folds, each trained only on
  data before its cutoff, so results aren't an accident of one quiet or busy month. Every lag
  feature is ≥ 28 days, and a unit test proves that changing demand inside the forecast window
  never changes the features used to predict it.
- **Always include naive baselines.** A model that can't beat "same day last week" isn't worth
  deploying; MASE reports every model relative to that bar.
- **One global model vs. one model per series.** LightGBM learns shared patterns (holidays,
  weekly cycles, category seasonality) across all 291 series in a single fit and matches per-series
  Prophet. That's how forecasting scales to tens of thousands of SKUs.
- **WAPE and MASE, not MAPE/sMAPE.** Most SKUs sell single-digit units/day, so
  percentage errors explode near zero. WAPE weights errors by volume (what a planner
  cares about) and MASE is scale-free, so series of different sizes can be compared.
- **Safety stock scales with `√lead_time`, not lead time linearly** — demand
  uncertainty compounds over the replenishment window, which is the standard
  statistical result and is unit-tested in `tests/test_inventory_optimization.py`.
- **ABC/XYZ-differentiated service levels** rather than a single global target —
  justified empirically in the notebook (many high-revenue "A" SKUs are also
  demand-volatile "Y/Z"), not just asserted.

## Possible extensions
- Swap SQLite for Postgres/Snowflake (schema is portable as-is) for a
  multi-user warehouse story
- Ensemble Prophet + LightGBM (they win on different series) and select champions on a separate validation fold
- Add a promo/markdown calendar as an explicit Prophet regressor (promo spikes
  are already in the simulated demand signal, just not yet modeled as a
  regressor)
- Multi-echelon optimization (warehouse ↔ warehouse transfers) instead of
  treating each SKU-warehouse position independently
- Cost-based reorder policy backtesting (simulate holding + stockout cost
  under the computed policy vs. the network's original imperfect policy)

---

Built with pandas, SQLite, Prophet, statsmodels, LightGBM, scikit-learn, Streamlit, and
Plotly. Dataset is fully synthetic (deterministic, seeded) — see
`src/generate_data.py` for the simulation assumptions.
