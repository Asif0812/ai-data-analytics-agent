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

active_db = st.session_state["custom_db"] or str(DB_PATH)
active_table = st.session_state["custom_table"] or "shipments"
is_custom_dataset = bool(st.session_state["custom_db"])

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
    else:
        st.caption("Active Dataset: DataCo Supply Chain")
    api_key = st.text_input("Gemini API Key (Session Only)", type="password")
    st.caption("Stored only in memory; never saved to disk or GitHub.")

# --- PAGE 1: HOME ---
if page == "Home":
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
        mkt_summary["margin_pct"] = (mkt_summary["profit"] / mkt_summary["sales"].replace(0, pd.NA)) * 100
        alerts = []
        for _, row in mkt_summary.iterrows():
            reasons = []
            if row["late_pct"] > 55:
                reasons.append(f"Late {row['late_pct']:.1f}% (>55%)")
            if pd.notna(row["margin_pct"]) and row["margin_pct"] < 0:
                reasons.append(f"Margin {row['margin_pct']:.1f}% (<0%)")
            if reasons:
                alerts.append(f"**{row['market']}**: " + ", ".join(reasons))
        if alerts:
            st.warning("Anomaly Alerts: " + " | ".join(alerts))

        st.divider()
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            if "month" in fdf.columns:
                monthly = fdf.groupby("month", as_index=False)["sales"].sum().sort_values("month")
                fig1 = px.line(monthly, x="month", y="sales", markers=True, title="Monthly Sales Trend", template="plotly_dark")
                st.plotly_chart(style_chart(fig1), use_container_width=True)

        with r1c2:
            mode_late = (
                fdf.groupby("shipping_mode", as_index=False)["late_delivery_risk"]
                .mean()
                .sort_values("late_delivery_risk", ascending=False)
            )
            mode_late["late_delivery_pct"] = mode_late["late_delivery_risk"] * 100
            fig2 = px.bar(
                mode_late,
                x="shipping_mode",
                y="late_delivery_pct",
                color="shipping_mode",
                title="Late Delivery Rate (%) — Click Bar to Cross-Filter",
                template="plotly_dark",
            )
            ev2 = st.plotly_chart(style_chart(fig2, showlegend=False), use_container_width=True, on_select="rerun", key="chart_mode_cross")
            pts2 = (ev2 or {}).get("selection", {}).get("points", [])
            if pts2 and pts2[0].get("x") and st.session_state.get("cross_filter") != ("shipping_mode", pts2[0]["x"]):
                st.session_state["cross_filter"] = ("shipping_mode", pts2[0]["x"])
                st.rerun()

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            mkt_bar = mkt_summary.sort_values("profit", ascending=True)
            fig3 = px.bar(mkt_bar, x="profit", y="market", orientation="h", title="Profit by Market — Click Bar to Cross-Filter", template="plotly_dark")
            ev3 = st.plotly_chart(style_chart(fig3), use_container_width=True, on_select="rerun", key="chart_market_cross")
            pts3 = (ev3 or {}).get("selection", {}).get("points", [])
            if pts3 and pts3[0].get("y") and st.session_state.get("cross_filter") != ("market", pts3[0]["y"]):
                st.session_state["cross_filter"] = ("market", pts3[0]["y"])
                st.rerun()

        with r2c2:
            seg_df = fdf.groupby("customer_segment", as_index=False).agg(
                sales=("sales", "sum"),
                profit=("order_profit_per_order", "sum"),
            )
            fig4 = px.bar(seg_df, x="customer_segment", y=["sales", "profit"], barmode="group", title="Sales vs Profit by Customer Segment", template="plotly_dark")
            st.plotly_chart(style_chart(fig4), use_container_width=True)

        summary_lines = [
            f"- Total Sales: USD {total_sales / 1e6:,.2f}M",
            f"- Total Profit: USD {total_profit / 1e6:,.2f}M",
            f"- Profit Margin: {margin:,.1f}%",
            f"- Late Delivery Rate: {late_rate:,.1f}%",
            f"- Records: {len(fdf):,}",
        ]
    else:
        # Dynamic Dashboard for ANY uploaded CSV schema
        cat_cols = df.select_dtypes(exclude="number").columns.tolist()
        num_cols = df.select_dtypes(include="number").columns.tolist()

        fdf = df.copy()
        if cat_cols:
            filter_col = st.selectbox("Filter Column", cat_cols)
            vals = sorted(fdf[filter_col].dropna().astype(str).unique().tolist())
            sel_vals = st.multiselect(f"Filter {filter_col}", vals, default=vals[: min(len(vals), 20)])
            if sel_vals:
                fdf = fdf[fdf[filter_col].astype(str).isin(sel_vals)]

        k1, k2, k3 = st.columns(3)
        k1.metric("Rows", f"{len(fdf):,}")
        k2.metric("Columns", f"{len(fdf.columns)}")
        k3.metric("Numeric Columns", f"{len(num_cols)}")

        alerts = []
        summary_lines = [f"- Rows: {len(fdf):,}", f"- Columns: {len(fdf.columns)}"]

        if cat_cols and num_cols:
            c_left, c_right = st.columns(2)
            group_col = cat_cols[0]
            metric_col = num_cols[0]
            grouped = fdf.groupby(group_col, as_index=False)[metric_col].sum().sort_values(metric_col, ascending=False).head(15)
            fig_a = px.bar(grouped, x=group_col, y=metric_col, title=f"Top {group_col} by {metric_col}", template="plotly_dark")
            c_left.plotly_chart(style_chart(fig_a), use_container_width=True)

            fig_b = px.pie(grouped.head(8), names=group_col, values=metric_col, title=f"{metric_col} Share by {group_col}", template="plotly_dark")
            c_right.plotly_chart(style_chart(fig_b), use_container_width=True)

        st.dataframe(fdf.head(100), use_container_width=True)

    report_md = build_executive_report(summary_lines, alerts, st.session_state["messages"])
    ex1, ex2 = st.columns(2)
    ex1.download_button("Export Executive Report (Markdown)", report_md.encode("utf-8"), file_name="executive_report.md", mime="text/markdown", use_container_width=True)
    ex2.download_button("Export Printable Report (HTML / Save as PDF)", build_printable_html(report_md).encode("utf-8"), file_name="executive_report.html", mime="text/html", use_container_width=True)

# --- PAGE 3: AI SQL AGENT ---
elif page == "AI SQL Agent":
    st.title("AI SQL Analytics Agent")
    st.caption(f"Active source: `{Path(active_db).name}` -> table `{active_table}`")

    for idx, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(msg["sql"], language="sql")
            if msg.get("df") is not None and not msg["df"].empty:
                render_ai_chart(msg["df"], msg.get("chart_type", "bar"))
                st.dataframe(msg["df"].head(100), use_container_width=True)
            if msg.get("followups"):
                cols = st.columns(len(msg["followups"]))
                for f_i, fq in enumerate(msg["followups"]):
                    if cols[f_i].button(fq, key=f"fq_{idx}_{f_i}", use_container_width=True):
                        st.session_state["pending_question"] = fq
                        st.rerun()

    typed_q = st.chat_input("Ask anything about the active dataset...")
    question = typed_q or st.session_state.pop("pending_question", "")

    if question:
        if not api_key.strip():
            st.warning("Please enter your Gemini API Key in the sidebar first.")
            st.stop()

        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Planning, querying SQLite, routing chart, and verifying..."):
                state = run_agent(question, api_key, db_path=active_db, table_name=active_table)
                df, _ = execute_safe_sql(state["sql"], db_path=active_db) if state.get("sql") else (None, None)

            st.markdown(state["answer"])
            if state.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(state["sql"], language="sql")

            chart_type = state.get("chart_type", "bar")
            if isinstance(df, pd.DataFrame) and not df.empty:
                render_ai_chart(df, chart_type)
                st.dataframe(df.head(100), use_container_width=True)
                st.download_button("Download Result CSV", df.to_csv(index=False).encode("utf-8"), file_name="query_result.csv", mime="text/csv")

            followups = state.get("followups", [])
            if followups:
                cols = st.columns(len(followups))
                for f_i, fq in enumerate(followups):
                    if cols[f_i].button(fq, key=f"new_fq_{f_i}", use_container_width=True):
                        st.session_state["pending_question"] = fq
                        st.rerun()

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": state["answer"],
                "sql": state.get("sql", ""),
                "df": df,
                "chart_type": chart_type,
                "followups": followups,
            }
        )

# --- PAGE 4: UPLOAD CSV MODE ---
elif page == "Upload CSV":
    st.title("Upload Your Own CSV (Temporary SQLite)")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded:
        raw_df = pd.read_csv(uploaded)
        raw_df.columns = [re.sub(r"[^0-9a-zA-Z_]+", "_", c.strip()).strip("_").lower() for c in raw_df.columns]
        tmp_path = Path(tempfile.gettempdir()) / "uploaded_analytics.db"
        conn = sqlite3.connect(tmp_path)
        raw_df.to_sql("uploaded_data", conn, if_exists="replace", index=False)
        conn.close()

        st.session_state["custom_db"] = str(tmp_path)
        st.session_state["custom_table"] = "uploaded_data"
        st.session_state["custom_filename"] = uploaded.name
        st.session_state["cross_filter"] = None
        load_dashboard_data.clear()

        st.success(f"Loaded {len(raw_df):,} rows from `{uploaded.name}`. Home, Dashboard, and AI SQL Agent now use this dataset.")
        st.dataframe(raw_df.head(20), use_container_width=True)

    if st.session_state.get("custom_db") and st.button("Reset Back to Supply Chain DB"):
        st.session_state["custom_db"] = None
        st.session_state["custom_table"] = None
        st.session_state["custom_filename"] = None
        st.session_state["cross_filter"] = None
        load_dashboard_data.clear()
        st.rerun()