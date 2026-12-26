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

FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|replace|truncate)\b",
    re.IGNORECASE,
)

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


def is_safe_readonly_sql(sql: str) -> bool:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned or ";" in cleaned:
        return False
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        return False
    return FORBIDDEN_SQL_RE.search(cleaned) is None


def execute_readonly_sqlite(db_path: str, sql: str) -> tuple[pd.DataFrame, str | None]:
    if not is_safe_readonly_sql(sql):
        return pd.DataFrame(), "Blocked: Only read-only SELECT/WITH queries are allowed."
    resolved = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(sql.strip().rstrip(";"), conn)
        return df, None
    except Exception as exc:
        return pd.DataFrame(), f"SQLite read-only execution error: {exc}"
    finally:
        conn.close()


def normalize_sql_result(result) -> tuple[pd.DataFrame, str | None]:
    if isinstance(result, pd.DataFrame):
        return result, None

    if isinstance(result, tuple):
        if len(result) == 2 and result[0] is None:
            msg = str(result[1]) if result[1] else "SQL execution returned no rows."
            return pd.DataFrame(), msg

        if len(result) >= 2 and isinstance(result[0], bool):
            ok, payload = result[0], result[1]
            if isinstance(payload, pd.DataFrame):
                err = None if ok else (str(result[2]) if len(result) > 2 and result[2] else "Query warning")
                return payload, err
            return pd.DataFrame(), (str(payload) if payload else "Query failed")

        if len(result) >= 1 and isinstance(result[0], pd.DataFrame):
            err = str(result[1]) if len(result) > 1 and result[1] else None
            return result[0], err

        if len(result) >= 2 and isinstance(result[0], (list, tuple)):
            rows, cols = result[0], result[1]
            err = str(result[2]) if len(result) > 2 and result[2] else None
            try:
                cols_list = list(cols) if cols is not None else None
                return pd.DataFrame(rows, columns=cols_list), err
            except Exception as exc:
                return pd.DataFrame(), f"Tuple DataFrame conversion failed: {exc}"

        return (
            pd.DataFrame(),
            f"Unhandled tuple shape ({len(result)} items): {[type(x).__name__ for x in result]}",
        )

    return pd.DataFrame(), f"Unexpected SQL return type: {type(result).__name__}"


def run_query_for_dashboard(db_path: str, sql: str) -> tuple[pd.DataFrame, str | None]:
    df, err = normalize_sql_result(execute_safe_sql(db_path, sql))
    if df.empty and err and "only select" in err.lower() and is_safe_readonly_sql(sql):
        fallback_df, fallback_err = execute_readonly_sqlite(db_path, sql)
        if not fallback_df.empty:
            return fallback_df, None
        return fallback_df, fallback_err or err
    return df, err


def dataframe_to_markdown(df: pd.DataFrame, max_rows: int = 15) -> str:
    if df is None or df.empty:
        return ""
    sub = df.head(max_rows).copy()
    cols = [str(c).replace("|", "\\|") for c in sub.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in sub.iterrows():
        vals = [str(v).replace("|", "\\|").replace("\n", " ") for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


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

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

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
        kpi_cols[1].metric(f"Total {primary_col}", f"{float(df[primary_col].sum()):,.2f}")
        kpi_cols[2].metric(f"Avg {primary_col}", f"{float(df[primary_col].mean()):,.2f}")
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
        elif chart_type == "pie" and cat_cols:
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
        elif cat_cols:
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
                lines.append(dataframe_to_markdown(pdf_item, max_rows=15))

    lines.extend(["", "## AI Agent Q&A"])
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


def sanitize_table_name(filename: str) -> str:
    stem = Path(filename).stem.lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_")
    return cleaned or "uploaded_dataset"


def save_csv_to_sqlite(uploaded_file) -> tuple[str, str, pd.DataFrame]:
    df_csv = pd.read_csv(uploaded_file)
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
                    date