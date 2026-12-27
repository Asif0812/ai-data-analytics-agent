import html
import re
import sqlite3
import tempfile
import urllib.request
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
RELEASE_DB_URL = "https://github.com/Asif0812/ai-data-analytics-agent/releases/download/v1.0-data/analytics.db"
TMP_DB_PATH = Path(tempfile.gettempdir()) / "analytics.db"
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

DATACO_DEMO_PROMPTS = [
    "Show total sales and total profit by market, sorted by sales descending",
    "Show late delivery rate percentage by shipping mode",
    "Compare total sales, total profit, and order count by customer segment",
    "Show monthly sales trend across all orders",
]

SUPERSTORE_DEMO_PROMPTS = [
    "Show total sales and total profit by region, sorted by sales descending",
    "Compare total sales, total profit, and order quantity by category",
    "List top 10 sub-categories with lowest total profit and their total sales",
    "Show monthly sales and profit trend across order dates",
]

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 10px;
        padding: 12px 14px;
    }
    [data-testid="stMetric"]:hover {
        border-color: #38BDF8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_default_db() -> Path:
    if DB_PATH.exists() and DB_PATH.stat().st_size > 0:
        return DB_PATH
    if TMP_DB_PATH.exists() and TMP_DB_PATH.stat().st_size > 0:
        return TMP_DB_PATH
    if RELEASE_DB_URL:
        try:
            TMP_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(RELEASE_DB_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(TMP_DB_PATH, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if TMP_DB_PATH.exists() and TMP_DB_PATH.stat().st_size > 0:
                return TMP_DB_PATH
        except Exception as exc:
            st.session_state["db_download_error"] = str(exc)
            if TMP_DB_PATH.exists():
                TMP_DB_PATH.unlink(missing_ok=True)
    return DB_PATH


@st.cache_data(ttl=600)
def load_dashboard_data(db_path_str: str, table_name: str) -> pd.DataFrame:
    resolved = Path(db_path_str).resolve()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(f'SELECT * FROM "{table_name}";', conn)
    finally:
        conn.close()

    df.columns = [str(c).strip() for c in df.columns]
    if {"delivery_status", "late_delivery_risk"} <= set(df.columns):
        df["late_delivery_risk"] = df["late_delivery_risk"].where(df["delivery_status"] != "Shipping canceled")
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


def plot_clickable(fig, key_name: str, showlegend: bool | None = None):
    styled = style_chart(fig, showlegend=showlegend)
    try:
        return st.plotly_chart(styled, use_container_width=True, on_select="rerun", key=key_name)
    except TypeError:
        st.plotly_chart(styled, use_container_width=True, key=key_name)
        return None


def extract_selected_point(event) -> str | None:
    if not event:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if not isinstance(selection, dict):
        return None
    points = selection.get("points") or []
    if not points:
        return None
    pt = points[0]
    for k in ("label", "x", "y"):
        val = pt.get(k)
        if val not in (None, ""):
            return str(val)
    return None


def run_query_for_dashboard(db_path: str, sql: str) -> tuple[pd.DataFrame, str | None]:
    df, err = execute_safe_sql(sql, db_path=db_path)
    if err:
        return pd.DataFrame(), err
    return df, None


# Columns that are labels (never add them up) and measures that cannot be summed
LABEL_WORDS = {"id", "year", "month", "quarter", "week", "day", "code", "zip", "zipcode", "latitude", "longitude"}
NON_ADDITIVE_WORDS = {"rate", "pct", "percent", "percentage", "ratio", "margin", "avg", "average", "mean", "median", "price"}


def name_words(column: str) -> set[str]:
    return set(re.split(r"[^a-z]+", str(column).lower()))


def is_additive(column: str) -> bool:
    return not (name_words(column) & NON_ADDITIVE_WORDS)


def render_question_dashboard(
    df: pd.DataFrame,
    chart_type: str,
    question: str = "",
    sql: str = "",
    answer: str = "",
    key_prefix: str = "q",
):
    if df is None or df.empty:
        return

    num_cols = [c for c in df.select_dtypes(include="number").columns if not (name_words(c) & LABEL_WORDS)]
    num_cols.sort(key=lambda c: not is_additive(c))  # summable measures first
    cat_cols = [c for c in df.columns if c not in num_cols]
    if cat_cols:
        df = df.astype({c: str for c in cat_cols})

    hdr_l, hdr_r = st.columns([4, 1])
    hdr_l.markdown("#### Auto-Generated Question Dashboard")
    if hdr_r.button("Pin to Report", key=f"{key_prefix}_pin", use_container_width=True):
        pinned_item = {
            "question": question or "Custom Query",
            "answer": answer,
            "sql": sql,
            "chart_type": chart_type,
            "df": df.copy(),
            "pinned_at": datetime.now().strftime("%H:%M"),
        }
        st.session_state["pinned_insights"].append(pinned_item)
        st.toast("Pinned to Custom Report!", icon="📌")

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Rows", f"{len(df):,}")
    if num_cols:
        primary_col = num_cols[0]
        if is_additive(primary_col):
            kpi_cols[1].metric(f"Total {primary_col}", f"{float(df[primary_col].sum()):,.2f}")
            kpi_cols[2].metric(f"Avg {primary_col}", f"{float(df[primary_col].mean()):,.2f}")
        else:
            kpi_cols[1].metric(f"Max {primary_col}", f"{float(df[primary_col].max()):,.2f}")
            kpi_cols[2].metric(f"Min {primary_col}", f"{float(df[primary_col].min()):,.2f}")
        if cat_cols:
            top_row = df.sort_values(primary_col, ascending=False).iloc[0]
            kpi_cols[3].metric(f"Top {cat_cols[0]}", str(top_row[cat_cols[0]]))
        else:
            kpi_cols[3].metric(f"Max {primary_col}", f"{float(df[primary_col].max()):,.2f}")

    if not num_cols:
        st.dataframe(df, use_container_width=True)
        return

    c1, c2 = st.columns(2)
    with c1:
        if chart_type == "line" and len(df.columns) >= 2:
            fig = px.line(df.head(60), x=df.columns[0], y=num_cols[0], markers=True, template="plotly_dark", title=f"{num_cols[0]} Trend")
        elif chart_type == "pie" and cat_cols and is_additive(num_cols[0]):
            fig = px.pie(df.head(10), names=cat_cols[0], values=num_cols[0], template="plotly_dark", title=f"{num_cols[0]} Share")
        elif chart_type == "scatter" and len(num_cols) >= 2:
            hover_col = cat_cols[0] if cat_cols else None
            fig = px.scatter(df.head(200), x=num_cols[0], y=num_cols[1], hover_name=hover_col, template="plotly_dark", title="Metric Correlation")
        elif cat_cols:
            fig = px.bar(df.head(15), x=cat_cols[0], y=num_cols[0], color=cat_cols[0], template="plotly_dark", title=f"{num_cols[0]} by {cat_cols[0]}")
        else:
            fig = px.bar(df.head(15), y=num_cols[0], template="plotly_dark", title=num_cols[0])
        st.plotly_chart(style_chart(fig, showlegend=False), use_container_width=True, key=f"{key_prefix}_c1")

    with c2:
        if len(num_cols) >= 2 and cat_cols:
            melted = df.head(15).melt(
                id_vars=cat_cols[0],
                value_vars=num_cols[:2],
                var_name="metric",
                value_name="value",
            )
            fig2 = px.bar(melted, x=cat_cols[0], y="value", color="metric", barmode="group", template="plotly_dark", title="Multi-Metric Comparison")
            st.plotly_chart(style_chart(fig2, showlegend=True), use_container_width=True, key=f"{key_prefix}_c2")
        elif cat_cols and is_additive(num_cols[0]):
            fig2 = px.pie(df.head(10), names=cat_cols[0], values=num_cols[0], hole=0.45, template="plotly_dark", title="Contribution Breakdown")
            st.plotly_chart(style_chart(fig2, showlegend=True), use_container_width=True, key=f"{key_prefix}_c2")
        else:
            st.dataframe(df, use_container_width=True, key=f"{key_prefix}_c2_tbl")

    sales_col = next((c for c in num_cols if "sales" in c.lower()), None)
    profit_col = next((c for c in num_cols if "profit" in c.lower()), None)
    if sales_col and profit_col and cat_cols:
        mdf = df.copy()
        mdf["profit_margin_pct"] = mdf.apply(
            lambda r: (float(r[profit_col]) / float(r[sales_col]) * 100) if float(r[sales_col]) else 0.0,
            axis=1,
        )
        fig_m = px.bar(
            mdf.sort_values("profit_margin_pct", ascending=True),
            x="profit_margin_pct",
            y=cat_cols[0],
            orientation="h",
            template="plotly_dark",
            title="Profit Margin (%) by Segment",
        )
        st.plotly_chart(style_chart(fig_m, showlegend=False), use_container_width=True, key=f"{key_prefix}_margin")

    st.dataframe(df, use_container_width=True, key=f"{key_prefix}_tbl")
    st.download_button(
        "Download Question Data (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="question_dashboard_data.csv",
        mime="text/csv",
        key=f"{key_prefix}_csv",
    )


def render_data_health_audit(df: pd.DataFrame):
    st.subheader("Data Health Audit")
    dup_count = int(df.duplicated().sum())
    num_cols = df.select_dtypes(include="number").columns.tolist()
    date_cols = [c for c in df.columns if "date" in c.lower()]
    cat_cols = [c for c in df.columns if c not in num_cols and c not in date_cols]

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Duplicate Rows", f"{dup_count:,}")
    h2.metric("Numeric Columns", f"{len(num_cols)}")
    h3.metric("Date-Like Columns", f"{len(date_cols)}")
    h4.metric("Categorical Columns", f"{len(cat_cols)}")

    null_pct = (df.isna().mean() * 100).round(2)
    audit_df = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "missing_pct": [float(null_pct[c]) for c in df.columns],
            "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    ).sort_values("missing_pct", ascending=False)

    flags = []
    high_null_cols = audit_df[audit_df["missing_pct"] > 20.0]["column"].tolist()
    if high_null_cols:
        flags.append(f"High missing (>20%): {', '.join(high_null_cols[:5])}")
    if dup_count > 0:
        flags.append(f"{dup_count:,} duplicate rows detected")
    for pcol in [c for c in num_cols if "profit" in c.lower()]:
        neg_cnt = int((df[pcol] < 0).sum())
        if neg_cnt > 0:
            flags.append(f"{neg_cnt:,} negative values in {pcol}")

    if flags:
        st.warning("Quality Flags: " + " | ".join(flags))
    else:
        st.success("No major data quality issues detected.")

    st.dataframe(audit_df, use_container_width=True)


def to_markdown_table(df: pd.DataFrame) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            value = f"{value:,.2f}"
        return str(value).replace("|", "/").replace("\n", " ")

    rows = [list(df.columns)] + df.astype(object).values.tolist()
    lines = ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    lines.insert(1, "|" + " --- |" * len(df.columns))
    return "\n".join(lines)


def build_executive_report(
    summary_lines: list[str],
    alerts: list[str],
    messages: list[dict],
    pinned_insights: list[dict] | None = None,
) -> str:
    lines = [
        "# Analytics Executive Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## KPI Summary",
        *summary_lines,
        "",
        "## Rule-Based Anomaly Alerts",
        *(f"- {a}" for a in alerts or ["No critical threshold breaches detected."]),
    ]
    if pinned_insights:
        lines.extend(["", "## Pinned Custom Report Insights"])
        for idx, item in enumerate(pinned_insights, start=1):
            lines.append(f"\n### {idx}. {item.get('question', 'Insight')} ({item.get('pinned_at', '')})")
            if item.get("answer"):
                lines.append(item["answer"])
            if item.get("sql"):
                lines.append(f"```sql\n{item['sql']}\n```")
            pdf_item = item.get("df")
            if isinstance(pdf_item, pd.DataFrame) and not pdf_item.empty:
                lines.append("\n" + to_markdown_table(pdf_item.head(15)))

    lines.extend(["", "## AI Agent Q&A"])
    for m in messages:
        if m["role"] == "user":
            lines.append(f"\n### Q: {m['content']}")
        else:
            lines.append(m["content"])
            if m.get("sql"):
                lines.append(f"```sql\n{m['sql']}\n```")
    return "\n".join(lines)


def markdown_to_html(text: str) -> str:
    out, in_code, in_list, in_table = [], False, False, False

    def inline(value: str) -> str:
        value = html.escape(value, quote=False)
        value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", value)

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            out.append("</pre>" if in_code else "<pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(html.escape(line, quote=False))
            continue
        bullet = re.match(r"^([-*]|\d+\.)\s+(.*)", stripped)
        is_row = stripped.startswith("|") and stripped.endswith("|")
        if in_list and not bullet:
            out.append("</ul>")
            in_list = False
        if in_table and not is_row:
            out.append("</table>")
            in_table = False
        heading = re.match(r"^(#{1,6})\s+(.*)", stripped)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
        elif bullet:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(bullet.group(2))}</li>")
        elif is_row:
            if re.fullmatch(r"[|\s:-]+", stripped):
                continue
            tag = "td" if in_table else "th"
            if not in_table:
                out.append("<table>")
                in_table = True
            cells = "".join(f"<{tag}>{inline(c.strip())}</{tag}>" for c in stripped[1:-1].split("|"))
            out.append(f"<tr>{cells}</tr>")
        elif stripped:
            out.append(f"<p>{inline(stripped)}</p>")
    if in_code:
        out.append("</pre>")
    if in_list:
        out.append("</ul>")
    if in_table:
        out.append("</table>")
    return "\n".join(out)


def build_printable_html(markdown_text: str) -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Executive Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:auto;padding:32px;line-height:1.5;color:#111}}
h1,h2,h3{{color:#0F172A}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}
th,td{{border:1px solid #ccc;padding:6px 10px;text-align:left}}
th{{background:#E2E8F0}}
pre{{white-space:pre-wrap;background:#f4f4f4;padding:14px;border-radius:8px}}
</style></head><body>
{markdown_to_html(markdown_text)}
<script>window.print();</script></body></html>"""


def sanitize_table_name(filename: str) -> str:
    stem = Path(filename).stem.lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_")
    return cleaned or "uploaded_dataset"


def save_csv_to_sqlite(uploaded_file) -> tuple[str, str, pd.DataFrame]:
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            uploaded_file.seek(0)
            df_csv = pd.read_csv(uploaded_file, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    df_csv.columns = [str(c).strip().lower().replace(" ", "_") for c in df_csv.columns]
    table_name = sanitize_table_name(uploaded_file.name)
    out_path = Path(tempfile.gettempdir()) / f"custom_{table_name}.db"
    conn = sqlite3.connect(out_path)
    try:
        df_csv.to_sql(table_name, conn, if_exists="replace", index=False)
    finally:
        conn.close()
    return str(out_path), table_name, df_csv


# --- Session Defaults ---
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_question", "")
st.session_state.setdefault("cross_filter", None)
st.session_state.setdefault("custom_db", None)
st.session_state.setdefault("custom_table", None)
st.session_state.setdefault("custom_filename", None)
st.session_state.setdefault("db_download_error", None)
st.session_state.setdefault("pinned_insights", [])
st.session_state.setdefault("last_uploaded_df", None)

active_db = st.session_state["custom_db"] or str(ensure_default_db())
active_table = st.session_state["custom_table"] or "shipments"
is_custom_dataset = bool(st.session_state["custom_db"])
db_exists = is_custom_dataset or (Path(active_db).exists() and Path(active_db).stat().st_size > 0)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "Go to",
        ["Home", "Dashboard", "AI SQL Agent", "Custom Report", "Upload CSV"],
        label_visibility="collapsed",
    )
    st.divider()
    if is_custom_dataset:
        st.success(f"Active CSV: {st.session_state['custom_filename']}")
    elif db_exists:
        st.caption("Active Dataset: DataCo Supply Chain")
    else:
        st.warning("Default DB missing (Upload CSV to start)")
    st.caption(f"Pinned Insights: {len(st.session_state['pinned_insights'])}")
    api_key = st.text_input("Gemini API Key (Session Only)", type="password")
    st.caption("Stored only in memory; never saved to disk or GitHub.")

# --- PAGE 1: HOME ---
if page == "Home":
    if not db_exists:
        st.title("Supply Chain AI Analytics")
        msg = (
            "Default `data/analytics.db` is not available in this environment. "
            "Open **Upload CSV** from the sidebar to load a CSV file, then use **Dashboard** and **AI SQL Agent**."
        )
        if st.session_state.get("db_download_error"):
            msg += f"\n\nRelease download error: `{st.session_state['db_download_error']}`"
        st.warning(msg)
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
            f"**{len(df_home.columns)} columns**. Switch to **Dashboard** for interactive charts, "
            "**AI SQL Agent** for dynamic dashboards, or **Custom Report** for pinned insights."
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

    try:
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

                valid_dates = df["order_date"].dropna() if "order_date" in df.columns else pd.Series(dtype="datetime64[ns]")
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
            ].copy()

            if date_range and isinstance(date_range, (list, tuple)) and len(date_range) == 2 and "order_date" in fdf.columns:
                start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
                fdf = fdf[(fdf["order_date"] >= start_dt) & (fdf["order_date"] <= end_dt)]

            cf = st.session_state.get("cross_filter")
            if cf:
                col_name, col_val = cf
                if col_name in fdf.columns:
                    fdf = fdf[fdf[col_name].astype(str) == str(col_val)]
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
                late_pct=("late_delivery_risk", lambda s: float(s.mean() * 100)),
            )

            alerts = [
                f"{row['market']}: Late {row['late_pct']:.1f}% (>57.5%)"
                for _, row in mkt_summary.iterrows()
                if row["late_pct"] > 57.5
            ]
            if alerts:
                st.warning("Anomaly Alerts: " + " | ".join(alerts))

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Monthly Sales Trend")
                if "month" in fdf.columns:
                    monthly = (
                        fdf[fdf["month"] != "NaT"]
                        .groupby("month", as_index=False)["sales"]
                        .sum()
                        .sort_values("month")
                    )
                    fig_trend = px.line(monthly, x="month", y="sales", markers=True, template="plotly_dark")
                    plot_clickable(fig_trend, "trend_chart")

            with c2:
                st.subheader("Late Delivery Rate (%) — Click Bar to Cross-Filter")
                mode_late = (
                    fdf.groupby("shipping_mode", as_index=False)["late_delivery_risk"]
                    .mean()
                    .assign(late_delivery_pct=lambda d: d["late_delivery_risk"] * 100)
                    .sort_values("late_delivery_pct", ascending=False)
                )
                fig_late = px.bar(
                    mode_late,
                    x="shipping_mode",
                    y="late_delivery_pct",
                    color="shipping_mode",
                    template="plotly_dark",
                )
                ev_late = plot_clickable(fig_late, "late_chart", showlegend=False)
                picked_mode = extract_selected_point(ev_late)
                if picked_mode and st.session_state.get("cross_filter") != ("shipping_mode", picked_mode):
                    st.session_state["cross_filter"] = ("shipping_mode", picked_mode)
                    st.rerun()

            c3, c4 = st.columns(2)
            with c3:
                st.subheader("Profit by Market — Click Bar to Cross-Filter")
                mkt_bar = mkt_summary.sort_values("profit", ascending=True)
                fig_mkt = px.bar(mkt_bar, x="profit", y="market", orientation="h", template="plotly_dark")
                ev_mkt = plot_clickable(fig_mkt, "mkt_chart", showlegend=False)
                picked_mkt = extract_selected_point(ev_mkt)
                if picked_mkt and st.session_state.get("cross_filter") != ("market", picked_mkt):
                    st.session_state["cross_filter"] = ("market", picked_mkt)
                    st.rerun()

            with c4:
                st.subheader("Sales vs Profit by Customer Segment")
                seg_df = (
                    fdf.groupby("customer_segment", as_index=False)
                    .agg(sales=("sales", "sum"), profit=("order_profit_per_order", "sum"))
                    .melt(id_vars="customer_segment", value_vars=["sales", "profit"], var_name="variable", value_name="value")
                )
                fig_seg = px.bar(seg_df, x="customer_segment", y="value", color="variable", barmode="group", template="plotly_dark")
                plot_clickable(fig_seg, "seg_chart", showlegend=True)

            summary_lines = [
                f"- Total Sales: USD {total_sales / 1e6:,.2f}M",
                f"- Total Profit: USD {total_profit / 1e6:,.2f}M",
                f"- Profit Margin: {margin:,.1f}%",
                f"- Late Delivery Rate: {late_rate:,.1f}%",
                f"- Records: {len(fdf):,}",
            ]
            report_md = build_executive_report(
                summary_lines,
                alerts,
                st.session_state["messages"],
                st.session_state["pinned_insights"],
            )
            e1, e2 = st.columns(2)
            e1.download_button(
                "Export Executive Report (Markdown)",
                data=report_md,
                file_name="executive_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
            e2.download_button(
                "Export Printable Report (HTML / Save as PDF)",
                data=build_printable_html(report_md),
                file_name="executive_report.html",
                mime="text/html",
                use_container_width=True,
            )
        else:
            st.info("Custom schema detected — showing generic overview charts.")
            num_cols = df.select_dtypes(include="number").columns.tolist()
            cat_cols = [c for c in df.columns if c not in num_cols]
            if cat_cols and num_cols:
                fig_gen = px.bar(df.head(20), x=cat_cols[0], y=num_cols[0], template="plotly_dark")
                st.plotly_chart(style_chart(fig_gen), use_container_width=True)
            st.dataframe(df.head(100), use_container_width=True)
    except Exception as exc:
        st.error(f"Dashboard render error: {exc}")
        st.exception(exc)

# --- PAGE 3: AI SQL AGENT ---
elif page == "AI SQL Agent":
    st.title("AI SQL Agent — Dynamic Question Dashboard")
    if not db_exists:
        st.warning("No database found yet. Go to **Upload CSV** in the sidebar to load a dataset.")
        st.stop()

    demo_prompts = SUPERSTORE_DEMO_PROMPTS if is_custom_dataset else DATACO_DEMO_PROMPTS
    st.caption("One-Click Recruiter Demo Prompts:")
    p_cols = st.columns(len(demo_prompts))
    for i, demo_q in enumerate(demo_prompts):
        short_label = demo_q.split(",")[0][:34]
        if p_cols[i].button(short_label, key=f"demo_q_{i}", use_container_width=True):
            st.session_state["pending_question"] = demo_q
            st.rerun()

    try:
        for idx, msg in enumerate(st.session_state["messages"]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sql_err"):
                    st.error(f"SQL execution error: {msg['sql_err']}")
                if msg.get("sql"):
                    st.code(msg["sql"], language="sql")
                if msg.get("df") is not None and not msg["df"].empty:
                    render_question_dashboard(
                        msg["df"],
                        msg.get("chart_type", "none"),
                        question=msg.get("question", ""),
                        sql=msg.get("sql", ""),
                        answer=msg.get("content", ""),
                        key_prefix=f"hist_{idx}",
                    )

        typed_prompt = st.chat_input("Ask a question about your dataset (read-only SQL)")
        prompt = typed_prompt or st.session_state.pop("pending_question", "")
        if prompt:
            if not api_key:
                st.warning("Please enter your **Gemini API Key** in the sidebar first.")
            else:
                st.session_state["messages"].append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Generating SQL & building question dashboard..."):
                        result = run_agent(
                            question=prompt,
                            db_path=active_db,
                            table_name=active_table,
                            api_key=api_key,
                        )
                        sql = result.get("sql", "")
                        answer = result.get("answer", "Done.")
                        chart_type = result.get("chart_type", "none")
                        res_df = pd.DataFrame()
                        sql_err = None
                        if sql:
                            res_df, sql_err = run_query_for_dashboard(active_db, sql)

                        st.markdown(answer)
                        if sql_err:
                            st.error(f"SQL execution error: {sql_err}")
                        if sql:
                            st.code(sql, language="sql")
                        if sql and not sql_err and res_df.empty:
                            st.info("The query ran, but no rows matched.")
                        if not res_df.empty:
                            render_question_dashboard(
                                res_df,
                                chart_type,
                                question=prompt,
                                sql=sql,
                                answer=answer,
                                key_prefix=f"live_{len(st.session_state['messages'])}",
                            )

                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "question": prompt,
                                "content": answer,
                                "sql": sql,
                                "sql_err": sql_err,
                                "df": res_df,
                                "chart_type": chart_type,
                                "followups": result.get("followups", []),
                            }
                        )

        last = st.session_state["messages"][-1] if st.session_state["messages"] else {}
        for i, question in enumerate(last.get("followups", [])):
            st.button(
                question,
                key=f"followup_{len(st.session_state['messages'])}_{i}",
                on_click=st.session_state.update,
                kwargs={"pending_question": question},
            )
    except Exception as exc:
        st.error(f"AI SQL Agent error: {exc}")
        st.exception(exc)

# --- PAGE 4: CUSTOM REPORT ---
elif page == "Custom Report":
    st.title("Pinned Custom Report")
    pinned = st.session_state["pinned_insights"]
    if not pinned:
        st.info("No insights pinned yet. Click **Pin to Report** on any query dashboard in the **AI SQL Agent**.")
    else:
        top_l, top_r, top_c = st.columns([3, 1, 1])
        report_md = build_executive_report(
            [f"- Active Table: `{active_table}`", f"- Pinned Insights: {len(pinned)}"],
            [],
            [],
            pinned,
        )
        top_r.download_button(
            "Download MD",
            data=report_md,
            file_name="custom_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        top_c.download_button(
            "Printable HTML",
            data=build_printable_html(report_md),
            file_name="custom_report.html",
            mime="text/html",
            use_container_width=True,
        )
        if top_l.button("Clear All Pinned Insights"):
            st.session_state["pinned_insights"] = []
            st.rerun()

        for i, item in enumerate(pinned):
            st.divider()
            st.subheader(f"{i + 1}. {item.get('question', 'Insight')}")
            st.caption(f"Pinned at {item.get('pinned_at', '')}")
            if item.get("answer"):
                st.markdown(item["answer"])
            if item.get("sql"):
                st.code(item["sql"], language="sql")
            pdf_item = item.get("df")
            if isinstance(pdf_item, pd.DataFrame) and not pdf_item.empty:
                st.dataframe(pdf_item, use_container_width=True)

# --- PAGE 5: UPLOAD CSV ---
elif page == "Upload CSV":
    st.title("Upload CSV")
    try:
        uploaded = st.file_uploader("Upload a CSV file to override the default dataset", type=["csv"])
        if uploaded is not None:
            db_out, tbl_name, df_csv = save_csv_to_sqlite(uploaded)
            st.session_state["custom_db"] = db_out
            st.session_state["custom_table"] = tbl_name
            st.session_state["custom_filename"] = uploaded.name
            st.session_state["last_uploaded_df"] = df_csv
            st.session_state["cross_filter"] = None
            st.success(f"Loaded `{uploaded.name}` into table `{tbl_name}`. Switch to **Home**, **Dashboard**, or **AI SQL Agent**.")
            render_data_health_audit(df_csv)
        elif isinstance(st.session_state.get("last_uploaded_df"), pd.DataFrame):
            render_data_health_audit(st.session_state["last_uploaded_df"])

        if st.session_state.get("custom_db") and st.button("Reset to Default DataCo DB"):
            st.session_state["custom_db"] = None
            st.session_state["custom_table"] = None
            st.session_state["custom_filename"] = None
            st.session_state["last_uploaded_df"] = None
            st.session_state["cross_filter"] = None
            st.rerun()
    except Exception as exc:
        st.error(f"Upload CSV error: {exc}")
        st.exception(exc)