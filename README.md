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
> - A per-SKU **Prophet vs. Holt-Winters** forecasting bake-off: Prophet wins 62.5% of 291 series, Holt-Winters the rest — validating a per-series model choice over picking one algorithm globally
> - **173 of 291** SKU-warehouse positions need reorder action today; **66 are already stocked out**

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
       (Prophet vs. Holt-Winters                (safety stock, reorder point,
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
- `forecasting.py` — a per-SKU/warehouse **Prophet vs. Holt-Winters (statsmodels ETS)** bake-off: each model is scored on a 60-day holdout, the winner is refit on full history for a 92-day forward forecast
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
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# full pipeline: generate data -> load SQLite -> clean -> forecast -> reorder alerts
python src/run_pipeline.py          # ~4-5 minutes (the forecasting bake-off is the slow step)
python src/run_pipeline.py --skip-forecast   # skip Prophet/Holt-Winters if you just want the rest

streamlit run dashboard/app.py      # interactive dashboard
jupyter lab notebooks/01_eda_and_insights.ipynb   # or just open it — outputs are pre-baked

pytest tests/ -v                    # 14 unit tests on the cleaning + inventory-math logic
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
  forecasting.py                Prophet vs. Holt-Winters bake-off
  inventory_optimization.py     safety stock / reorder point / EOQ / alerts
  viz_theme.py                  shared, colorblind-safe chart palette
  run_pipeline.py                end-to-end orchestrator
dashboard/app.py                Streamlit app
notebooks/01_eda_and_insights.ipynb   EDA + findings (pre-executed)
tests/                          pytest unit tests
reports/figures/                exported chart PNGs
data/                           raw/processed CSVs + SQLite DB (generated; gitignored)
```

## Why these modeling choices

- **Prophet vs. Holt-Winters, per series, not one model for everything.** Fast-moving,
  holiday-sensitive SKUs (electronics, apparel) tend to favor Prophet's explicit
  seasonality + US-holiday regressors; low-volume, steady SKUs often do just as
  well with a much cheaper Holt-Winters fit. Comparing both on held-out error,
  per series, is how you'd actually defend a model choice to a demand-planning
  team rather than asserting one algorithm is "best."
- **MAE for model selection, not sMAPE.** Most SKUs sell single-digit units/day;
  percentage-error metrics are inherently unstable near zero. sMAPE is still
  reported for interpretability, but the bake-off picks winners on MAE.
- **Safety stock scales with `√lead_time`, not lead time linearly** — demand
  uncertainty compounds over the replenishment window, which is the standard
  statistical result and is unit-tested in `tests/test_inventory_optimization.py`.
- **ABC/XYZ-differentiated service levels** rather than a single global target —
  justified empirically in the notebook (many high-revenue "A" SKUs are also
  demand-volatile "Y/Z"), not just asserted.

## Possible extensions
- Swap SQLite for Postgres/Snowflake (schema is portable as-is) for a
  multi-user warehouse story
- Add a promo/markdown calendar as an explicit Prophet regressor (promo spikes
  are already in the simulated demand signal, just not yet modeled as a
  regressor)
- Multi-echelon optimization (warehouse ↔ warehouse transfers) instead of
  treating each SKU-warehouse position independently
- Cost-based reorder policy backtesting (simulate holding + stockout cost
  under the computed policy vs. the network's original imperfect policy)

---

Built with pandas, SQLite, Prophet, statsmodels, scikit-learn, Streamlit, and
Plotly. Dataset is fully synthetic (deterministic, seeded) — see
`src/generate_data.py` for the simulation assumptions.
