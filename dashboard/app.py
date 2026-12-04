"""
Supply Chain & Inventory Optimization -- interactive dashboard.

Run with:  streamlit run dashboard/app.py

Reads exclusively from the curated SQLite tables produced by
src/run_pipeline.py (clean_daily_inventory, clean_shipments,
demand_forecast, reorder_alerts) -- no raw/messy data touches the UI.
"""
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.viz_theme import CATEGORICAL, URGENCY_COLOR, plotly_template  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"

st.set_page_config(page_title="Supply Chain & Inventory Optimization", layout="wide", page_icon="📦")
plotly_template()


@st.cache_data
def load_data():
    conn = sqlite3.connect(DB_PATH)
    inv = pd.read_sql("SELECT * FROM clean_daily_inventory", conn)
    inv["date"] = pd.to_datetime(inv["date"])
    products = pd.read_sql("SELECT * FROM clean_products", conn)
    shipments = pd.read_sql("SELECT * FROM clean_shipments", conn)
    forecast = pd.read_sql("SELECT * FROM demand_forecast", conn)
    forecast["date"] = pd.to_datetime(forecast["date"])
    alerts = pd.read_sql("SELECT * FROM reorder_alerts", conn)
    suppliers = pd.read_sql("SELECT * FROM raw_suppliers", conn)
    metrics = pd.read_sql("SELECT * FROM forecast_backtest_metrics", conn)
    summary = pd.read_sql("SELECT * FROM forecast_model_summary", conn)
    importance = pd.read_sql("SELECT * FROM forecast_feature_importance", conn)
    conn.close()
    inv = inv.merge(products[["sku_id", "product_name", "category"]], on="sku_id", how="left")
    inv["demand"] = inv["units_sold"] + inv["lost_sales_units"]
    return inv, products, shipments, forecast, alerts, suppliers, metrics, summary, importance


inv, products, shipments, forecast, alerts, suppliers, metrics, summary, importance = load_data()

st.title("Supply Chain & Inventory Optimization")
st.caption(
    "Synthetic 3.7-year multi-warehouse dataset · SQL for extraction & KPIs · "
    "5-model rolling-origin forecast backtest (incl. global LightGBM) · forecast-driven reorder alerts"
)

# ---------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------
st.sidebar.header("Filters")
categories = sorted(products["category"].unique())
sel_categories = st.sidebar.multiselect("Category", categories, default=categories)
warehouses = sorted(inv["warehouse_id"].unique())
sel_warehouses = st.sidebar.multiselect("Warehouse", warehouses, default=warehouses)

filtered_skus = products[products["category"].isin(sel_categories)]["sku_id"]
inv_f = inv[inv["sku_id"].isin(filtered_skus) & inv["warehouse_id"].isin(sel_warehouses)]
alerts_f = alerts[alerts["sku_id"].isin(filtered_skus) & alerts["warehouse_id"].isin(sel_warehouses)]

# ---------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------
total_revenue = (inv_f["units_sold"] * inv_f.merge(products[["sku_id", "unit_price_usd"]], on="sku_id")["unit_price_usd"]).sum()
stockout_rate = inv_f["is_stockout"].mean() * 100
lost_units = inv_f["lost_sales_units"].sum()
critical_count = (alerts_f["urgency"] == "CRITICAL - stocked out").sum()
action_count = (alerts_f["urgency"] != "OK").sum()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total revenue (period)", f"${total_revenue / 1e6:.2f}M")
c2.metric("Stockout rate", f"{stockout_rate:.1f}%")
c3.metric("Units of lost demand", f"{int(lost_units):,}")
c4.metric("Positions needing action", f"{action_count} / {len(alerts_f)}")
c5.metric("Critical (stocked out now)", int(critical_count))

st.divider()

tab_overview, tab_forecast, tab_alerts, tab_suppliers, tab_abcxyz = st.tabs(
    ["Overview", "Demand Forecast", "Reorder Alerts", "Supplier OTIF", "ABC/XYZ Matrix"]
)

# ---------------------------------------------------------------------
# Overview tab
# ---------------------------------------------------------------------
with tab_overview:
    col1, col2 = st.columns(2)

    daily_rev = inv_f.merge(products[["sku_id", "unit_price_usd"]], on="sku_id")
    daily_rev["revenue"] = daily_rev["units_sold"] * daily_rev["unit_price_usd"]
    ts = daily_rev.groupby([pd.Grouper(key="date", freq="MS"), "category"])["revenue"].sum().reset_index()
    fig = px.line(ts, x="date", y="revenue", color="category", title="Monthly Revenue by Category",
                  color_discrete_sequence=CATEGORICAL)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02), yaxis_title="Revenue (USD)", xaxis_title=None)
    col1.plotly_chart(fig, use_container_width=True, theme=None)

    stockouts_by_cat = inv_f.groupby("category")["is_stockout"].mean().sort_values(ascending=False).reset_index()
    stockouts_by_cat["is_stockout"] *= 100
    fig2 = px.bar(stockouts_by_cat, x="is_stockout", y="category", orientation="h",
                  title="Stockout Rate by Category", color_discrete_sequence=[CATEGORICAL[7]])
    fig2.update_layout(xaxis_title="Stockout rate (%)", yaxis_title=None)
    col2.plotly_chart(fig2, use_container_width=True, theme=None)

    st.subheader("Inventory Turnover (top movers vs. slow movers)")
    turnover = inv_f.groupby(["sku_id", "warehouse_id"]).agg(
        avg_on_hand=("on_hand_qty", "mean"), total_sold=("units_sold", "sum")
    ).reset_index()
    turnover["turnover_ratio"] = turnover["total_sold"] / turnover["avg_on_hand"].replace(0, pd.NA)
    turnover = turnover.merge(products[["sku_id", "product_name", "category"]], on="sku_id").dropna()
    fig3 = px.histogram(turnover, x="turnover_ratio", nbins=40, color_discrete_sequence=[CATEGORICAL[0]],
                         title="Distribution of Annualized Inventory Turnover Ratio")
    fig3.update_layout(xaxis_title="Turnover ratio (units sold / avg on-hand)", yaxis_title="SKU-warehouse pairs")
    st.plotly_chart(fig3, use_container_width=True, theme=None)

# ---------------------------------------------------------------------
# Forecast tab
# ---------------------------------------------------------------------
with tab_forecast:
    st.subheader("Next-quarter demand forecast")
    sku_options = sorted(filtered_skus.unique())
    sel_sku = st.selectbox("SKU", sku_options, index=0 if sku_options else None)
    wh_options = sorted(forecast[forecast["sku_id"] == sel_sku]["warehouse_id"].unique()) if sel_sku else []
    sel_wh = st.selectbox("Warehouse", wh_options, index=0 if wh_options else None)

    if sel_sku and sel_wh:
        hist = inv[(inv["sku_id"] == sel_sku) & (inv["warehouse_id"] == sel_wh)].sort_values("date").tail(180)
        fut = forecast[(forecast["sku_id"] == sel_sku) & (forecast["warehouse_id"] == sel_wh)].sort_values("date")
        model_used = fut["model_used"].iloc[0] if len(fut) else "n/a"

        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=hist["date"], y=hist["demand"], name="Historical demand (sales + lost sales)",
                                   line=dict(color=CATEGORICAL[0], width=2)))
        fig4.add_trace(go.Scatter(x=hist["date"], y=hist["units_sold"], name="Units sold",
                                   line=dict(color=CATEGORICAL[0], width=1, dash="dot"), opacity=0.6))
        fig4.add_trace(go.Scatter(x=fut["date"], y=fut["forecast_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig4.add_trace(go.Scatter(x=fut["date"], y=fut["forecast_lower"], line=dict(width=0), fill="tonexty",
                                   fillcolor="rgba(235,104,52,0.15)", name="90% interval", hoverinfo="skip"))
        fig4.add_trace(go.Scatter(x=fut["date"], y=fut["forecast_units"], name=f"Forecast ({model_used})",
                                   line=dict(color=CATEGORICAL[1], width=2, dash="dash")))
        fig4.update_layout(title=f"{sel_sku} @ {sel_wh} — last 180 days + 92-day forecast",
                            yaxis_title="Units/day", legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig4, use_container_width=True, theme=None)

    st.subheader("Model comparison: rolling-origin backtest (4 folds x 28 days, all series)")
    st.caption("WAPE = total absolute error / total demand. MASE < 1 beats 'same day last week'. "
               "Bias > 0 means over-forecasting. Coverage = share of actuals inside the 90% band.")
    colA, colB = st.columns([3, 2])
    show = summary.copy()
    for c in ["wape", "bias", "coverage_90"]:
        show[c] = (show[c] * 100).round(1)
    show["median_mase"] = show["median_mase"].round(3)
    colA.dataframe(show.rename(columns={"wape": "WAPE %", "median_mase": "Median MASE", "bias": "Bias %",
                                        "coverage_90": "90% coverage %"}),
                   use_container_width=True, hide_index=True)
    win_counts = metrics["champion_model"].value_counts().reset_index()
    win_counts.columns = ["model", "series"]
    fig5 = px.bar(win_counts, x="series", y="model", orientation="h", color_discrete_sequence=[CATEGORICAL[0]],
                  title="Champion model per SKU-warehouse (lowest backtest WAPE)")
    fig5.update_layout(yaxis_title=None, xaxis_title="Series")
    colB.plotly_chart(fig5, use_container_width=True, theme=None)

    colC, colD = st.columns(2)
    fig6 = px.bar(importance.head(10).iloc[::-1], x="importance_share", y="feature", orientation="h",
                  title="LightGBM: what drives the forecast (share of gain)",
                  color_discrete_sequence=[CATEGORICAL[1]])
    fig6.update_layout(yaxis_title=None, xaxis_title="Share of total gain", xaxis_tickformat=".0%")
    colC.plotly_chart(fig6, use_container_width=True, theme=None)
    wape_cols = [c for c in metrics.columns if c.startswith("wape_")]
    colD.markdown("**Per-series backtest WAPE by model**")
    colD.dataframe(metrics[["sku_id", "warehouse_id", "champion_model", "champion_wape"] + wape_cols]
                   .sort_values("champion_wape").round(3),
                   use_container_width=True, hide_index=True, height=360)

# ---------------------------------------------------------------------
# Alerts tab
# ---------------------------------------------------------------------
with tab_alerts:
    st.subheader("Reorder alerts (safety-stock-driven)")
    urgency_order = ["CRITICAL - stocked out", "HIGH - below safety stock", "MEDIUM - reorder now", "OK"]
    counts = alerts_f["urgency"].value_counts().reindex(urgency_order).fillna(0).reset_index()
    counts.columns = ["urgency", "count"]
    fig6 = px.bar(counts, x="urgency", y="count", color="urgency", color_discrete_map=URGENCY_COLOR,
                  title="SKU-Warehouse Positions by Urgency")
    fig6.update_layout(showlegend=False, xaxis_title=None)
    st.plotly_chart(fig6, use_container_width=True, theme=None)

    show_urgent_only = st.checkbox("Show only positions needing action", value=True)
    table = alerts_f[alerts_f["urgency"] != "OK"] if show_urgent_only else alerts_f
    table = table.sort_values(by="urgency", key=lambda s: s.map({u: i for i, u in enumerate(urgency_order)}))
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download alerts as CSV", table.to_csv(index=False), "reorder_alerts.csv", "text/csv")

# ---------------------------------------------------------------------
# Supplier OTIF tab
# ---------------------------------------------------------------------
with tab_suppliers:
    st.subheader("Supplier On-Time-In-Full (OTIF) scorecard")
    shp = shipments[shipments["status"] != "Cancelled"].merge(suppliers, on="supplier_id")
    otif = shp.groupby(["supplier_id", "supplier_name", "country"]).agg(
        shipments=("shipment_id", "count"),
        pct_on_time=("is_on_time", "mean"),
        pct_in_full=("is_in_full", "mean"),
        pct_otif=("is_otif", "mean"),
        avg_lead_time=("base_lead_time_days", "mean"),
    ).reset_index()
    for c in ["pct_on_time", "pct_in_full", "pct_otif"]:
        otif[c] *= 100
    otif = otif.sort_values("pct_otif")

    fig7 = px.bar(otif, x="pct_otif", y="supplier_name", color="country", orientation="h",
                  color_discrete_sequence=CATEGORICAL, title="OTIF % by Supplier (domestic vs. overseas)")
    fig7.update_layout(xaxis_title="OTIF %", yaxis_title=None)
    st.plotly_chart(fig7, use_container_width=True, theme=None)
    st.dataframe(otif.round(1), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# ABC/XYZ tab
# ---------------------------------------------------------------------
with tab_abcxyz:
    st.subheader("ABC/XYZ Inventory Segmentation")
    rev = inv.merge(products[["sku_id", "unit_price_usd"]], on="sku_id")
    rev["revenue"] = rev["units_sold"] * rev["unit_price_usd"]
    sku_rev = rev.groupby("sku_id")["revenue"].sum().sort_values(ascending=False)
    cum_pct = sku_rev.cumsum() / sku_rev.sum()
    abc_class = cum_pct.map(lambda p: "A" if p <= 0.80 else ("B" if p <= 0.95 else "C"))

    demand_stats = rev.groupby("sku_id")["units_sold"].agg(["mean", "std"]).fillna(0)
    cv = (demand_stats["std"] / demand_stats["mean"].replace(0, pd.NA)).fillna(0)
    xyz_class = cv.map(lambda c: "X" if c < 0.5 else ("Y" if c < 1.0 else "Z"))

    seg = pd.DataFrame({"sku_id": sku_rev.index, "revenue": sku_rev.values, "abc": abc_class.values, "xyz": xyz_class.reindex(sku_rev.index).values})
    matrix = seg.groupby(["abc", "xyz"]).size().reset_index(name="sku_count")
    matrix_pivot = matrix.pivot(index="abc", columns="xyz", values="sku_count").reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"]).fillna(0)

    fig8 = px.imshow(matrix_pivot, text_auto=True, color_continuous_scale="Blues",
                      title="ABC (revenue) x XYZ (demand predictability) — SKU count per segment",
                      labels=dict(color="SKU count"))
    st.plotly_chart(fig8, use_container_width=True, theme=None)
    st.caption(
        "**A** = top 80% of revenue, **B** = next 15%, **C** = last 5%.  "
        "**X** = stable demand (CV<0.5), **Y** = variable (0.5-1.0), **Z** = erratic (>1.0).  "
        "AX/AY items justify tight safety stock & frequent review; CZ items justify loose, low-touch control."
    )
