import sqlite3
from pathlib import Path
import pandas as pd
import sqlparse

DEFAULT_DB_PATH = Path("data/analytics.db")
FORBIDDEN_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "ATTACH",
    "PRAGMA",
    "VACUUM",
}


def is_safe_select(sql: str) -> tuple[bool, str]:
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        return False, "Empty SQL query."
    parsed = sqlparse.parse(cleaned)
    if len(parsed) != 1:
        return False, "Only a single SQL statement is allowed."
    stmt = parsed[0]
    if stmt.get_type() != "SELECT":
        return False, "Blocked: Only SELECT queries are allowed."
    tokens = {tok.value.upper() for tok in stmt.flatten() if not tok.is_whitespace}
    blocked = tokens.intersection(FORBIDDEN_KEYWORDS)
    if blocked:
        return False, f"Blocked forbidden SQL keywords: {', '.join(sorted(blocked))}"
    return True, ""


def get_db_schema(
    db_path: str | Path = DEFAULT_DB_PATH,
    table_name: str = "shipments",
) -> str:
    resolved_path = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{resolved_path}?mode=ro", uri=True)
    cur = conn.cursor()
    cur.execute(f'PRAGMA table_info("{table_name}");')
    cols = cur.fetchall()
    conn.close()
    col_lines = [f'  - "{c[1]}" ({c[2] or "TEXT"})' for c in cols]
    return f'Table: "{table_name}"\nColumns:\n' + "\n".join(col_lines)


def execute_safe_sql(
    sql: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[pd.DataFrame | None, str]:
    ok, reason = is_safe_select(sql)
    if not ok:
        return None, reason
    try:
        resolved_path = Path(db_path).resolve()
        conn = sqlite3.connect(f"file:{resolved_path}?mode=ro", uri=True)
        df = pd.read_sql_query(sql, conn)
        conn.close()
        return df, ""
    except Exception as exc:
        return None, str(exc)