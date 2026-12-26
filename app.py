import re
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.agent_graph import run_agent
from src.db_utils import execute_safe_sql

st.set_page_config(
    page_title="Supply Chain AI Analytics",
    page_icon="📊",
    layout="wide",
)

DB_PATH = Path("data/analytics.db")
import urllib.request

RELEASE_DB_URL = "https://github.com/Asif0812/ai-data-analytics-agent/releases/download/v1.0-data/analytics.db"
TMP_DB_PATH = Path(tempfile.gettempdir()) / "analytics.db"

def ensure_default_db() -> Path:
    if DB_PATH.exists():
        return DB_PATH
    if TMP_DB_PATH.exists() and TMP_DB_PATH.stat().st_size > 0:
        return TMP_DB_PATH
    if RELEASE_DB_URL:
        TMP_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RELEASE_DB_URL, TMP_DB_PATH)
        return TMP_DB_PATH
    return DB_PATH

CHART_BG = "#0F172A"

DATACO_REQUIRED_COLS = {
    "market",
    "shipping_mode",
    "order_status",
    "customer_segment",
    "sales",
    "order_profit_per_order",
    "late_delivery_risk",
    "order_date_(dateorders)",
}


@st.cache_data(ttl=600)
def load_dashboard_data(db_path_str: str, table_name: str) -> pd.DataFrame:
    resolved = Path(db_path_str).resolve()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    df = pd.read_sql_query(f'SELECT * FROM "{table_name}";', conn)
    conn.close()

    df.columns = [str(c).strip() for c in df.columns]
    if "order_date_(dateorders)" in df.columns:
        df["order_date"] = pd.to_datetime(df["order_date_(dateorders)"], errors="coerce")
        df["month"] = df["order_date"].dt.to_period("M").astype(str)
    return df


def style_chart(fig, showlegend: bool | None = None):
    fig.update_layout(
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font_color="#E2E8F0",
        margin=dict(l=16, r=16, t=44, b=16),
    )
    if showlegend is not None:
        fig.update_layout(showlegend=showlegend)
    return fig


def render_ai_chart(df: pd.DataFrame, chart_type: str):
    if df is None or df.empty or chart_type == "none":
        return
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    if not num_cols:
        return

    if chart_type == "line" and len(df.columns) >= 2:
        fig = px.line(df.head(60), x=df.columns[0], y=num_cols[0], markers=True, template="plotly_dark")
    elif chart_type == "pie" and cat_cols:
        fig = px.pie(df.head(10), names=cat_cols[0], values=num_cols[0], template="plotly_dark")
    elif chart_type == "scatter" and len(num_cols) >= 2:
        hover_col = cat_cols[0] if cat_cols else None
        fig = px.scatter(df.head(200), x=num_cols[0], y=num_cols[1], hover_name=hover_col, template="plotly_dark")
    elif cat_cols:
        fig = px.bar(df.head(15), x=cat_cols[0], y=num_cols[0], template="plotly_dark")
    else:
        return

    st.plotly_chart(style_chart(fig), use_container_width=True)


def build_executive_report(summary_lines: list[str], alerts: list[str], messages: list[dict]) -> str:
    lines = [
        "# Analytics Executive Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## KPI Summary",
        *summary_lines,
        "",
        "## Rule-Based Anomaly Alerts",
        *(f"- {a}" for a in alerts or ["No critical threshold breaches detected."]),
        "",
        "## AI Agent Q&A",
    ]
    for m in messages:
        if m["role"] == "user":
            lines.append(f"\n### Q: {m['content']}")
        else:
            lines.append(m["content"])
            if m.get("sql"):
                lines.append(f"```sql\n{m['sql']}\n```")
    return "\n".join(lines)


def build_printable_html(markdown_text: str) -> str:
    escaped = markdown_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Executive Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#0F172A;color:#E2E8F0;padding:32px;line-height:1.5}}
pre{{white-space:pre-wrap;background:#1E293B;padding:20px;border-radius:10px}}
@media print{{body{{background:#fff;color:#000}}pre{{background:#f4f4f4;color:#000}}}}
</style></head><body><pre>{escaped}</pre>
<script>window.print();</script></body></html>"""


# --- Session Defaults ---
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_question", "")
st.session_state.setdefault("cross_filter", None)
st.session_state.setdefault("custom_db", None)
st.session_state.setdefault("custom_table", None)
st.session_state.setdefault("custom_filename", None)

active_db = st.session_state["custom_db"] or str(ensure_default_db())
active_table = st.session_state["custom_table"] or "shipments"
is_custom_dataset = bool(st.session_state["custom_db"])
db_exists = is_custom_dataset or Path(active_db).exists()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "Go to",
        ["Home", "Dashboard", "AI SQL Agent", "Upload CSV"],
        label_visibility="collapsed",
    )
    st.divider()
    if is_custom_dataset:
        st.success(f"Active CSV: {st.session_state['custom_filename']}")
    elif Path(active_db).exists():
        st.caption("Active Dataset: DataCo Supply Chain")
    else:
        st.warning("Default DB missing (Upload CSV to start)")
    api_key = st.text_input("Gemini API Key (Session Only)", type="password")
    st.caption("Stored only in memory; never saved to disk or GitHub.")

# --- PAGE 1: HOME ---
if page == "Home":
    if not db_exists:
        st.title("Supply Chain AI Analytics")
        st.warning(
            "Default `data/analytics.db` is not in the GitHub repo (ignored by `.gitignore`). "
            "Open **Upload CSV** from the sidebar to load a CSV file, then use **Dashboard** and **AI SQL Agent**."
        )
        st.caption("Built by Asif Raza")
    else:
        df_home = load_dashboard_data(active_db, active_table)
        title_text = (
            f"Custom Dataset Analytics — {st.session_state['custom_filename']}"
            if is_custom_dataset
            else "Supply Chain AI Analytics"
        )
        st.title(title_text)
        st.write(
            f"Currently active table **`{active_table}`** with **{len(df_home):,} rows** and "
            f"**{len(df_home.columns)} columns**. Switch to **Dashboard** for interactive charts "
            "or **AI SQL Agent** to ask questions."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset Rows", f"{len(df_home):,}")
        c2.metric("Columns", f"{len(df_home.columns)}")
        c3.metric("Source Mode", "Uploaded CSV" if is_custom_dataset else "DataCo DB")
        c4.metric("SQL Guardrail", "Read-Only")
        st.caption("Built by Asif Raza")

# --- PAGE 2: INTERACTIVE DASHBOARD ---
elif page == "Dashboard":
    if not db_exists:
        st.title("Interactive Dashboard")
        st.warning("No database found yet. Go to **Upload CSV** in the sidebar to load a dataset.")
        st.stop()

    df = load_dashboard_data(active_db, active_table)
    st.title(
        f"Interactive Dashboard — {st.session_state['custom_filename']}"
        if is_custom_dataset
        else "Supply Chain Interactive Dashboard"
    )

    has_dataco_schema = DATACO_REQUIRED_COLS.issubset(set(df.columns))

    if has_dataco_schema:
        with st.expander("Slicers & Filters", expanded=True):
            s1, s2, s3, s4 = st.columns(4)
            markets = sorted(df["market"].dropna().unique().tolist())
            modes = sorted(df["shipping_mode"].dropna().unique().tolist())
            statuses = sorted(df["order_status"].dropna().unique().tolist())
            segments = sorted(df["customer_segment"].dropna().unique().tolist())

            sel_market = s1.multiselect("Market", markets, default=markets, key="sl_market")
            sel_mode = s2.multiselect("Shipping Mode", modes, default=modes, key="sl_mode")
            sel_status = s3.multiselect("Order Status", statuses, default=statuses, key="sl_status")
            sel_segment = s4.multiselect("Customer Segment", segments, default=segments, key="sl_seg")

            valid_dates = df["order_date"].dropna()
            d1, d2 = st.columns([3, 1])
            if not valid_dates.empty:
                min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
                date_range = d1.date_input("Order Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
            else:
                date_range = None
            if d2.button("Reset All Filters", use_container_width=True):
                st.session_state["cross_filter"] = None
                st.rerun()

        fdf = df[
            df["market"].isin(sel_market)
            & df["shipping_mode"].isin(sel_mode)
            & df["order_status"].isin(sel_status)
            & df["customer_segment"].isin(sel_segment)
        ]
        if date_range and isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
            fdf = fdf[(fdf["order_date"] >= start_dt) & (fdf["order_date"] <= end_dt)]

        cf = st.session_state.get("cross_filter")
        if cf:
            col_name, col_val = cf
            if col_name in fdf.columns:
                fdf = fdf[fdf[col_name] == col_val]
                b1, b2 = st.columns([5, 1])
                b1.info(f"Cross-filtered by **{col_name} = {col_val}**")
                if b2.button("Clear Click", use_container_width=True):
                    st.session_state["cross_filter"] = None
                    st.rerun()

        if fdf.empty:
            st.warning("No records match the active slicers/cross-filter.")
            st.stop()

        total_sales = float(fdf["sales"].sum())
        total_profit = float(fdf["order_profit_per_order"].sum())
        margin = (total_profit / total_sales * 100) if total_sales else 0.0
        late_rate = float(fdf["late_delivery_risk"].mean() * 100)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Sales", f"USD {total_sales / 1e6:,.2f}M")
        k2.metric("Total Profit", f"USD {total_profit / 1e6:,.2f}M")
        k3.metric("Profit Margin", f"{margin:,.1f}%")
        k4.metric("Late Delivery Rate", f"{late_rate:,.1f}%")
        k5.metric("Records", f"{len(fdf):,}")

        mkt_summary = fdf.groupby("market", as_index=False).agg(
            sales=("sales", "sum"),
            profit=("order_profit_per_order", "sum"),
            late_pct=("late_delivery_risk", lambda s: s.mean() * 100),
        )
