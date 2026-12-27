import getpass
import os
import sqlite3
import time

import pandas as pd

from src.agent_graph import execute_sql_node, generate_sql_node

DB = "data/analytics.db"
OK = "delivery_status <> 'Shipping canceled'"
LATE = "ROUND(AVG(late_delivery_risk)*100, 2)"
MONTH = 'substr("order_date_(dateorders)", 1, 7)'
YEAR = 'substr("order_date_(dateorders)", 1, 4)'

# (question, correct SQL)
TESTS = [
    ("How many orders are there in total?", "SELECT COUNT(DISTINCT order_id) FROM shipments"),
    ("How many order items are there?", "SELECT COUNT(*) FROM shipments"),
    ("How many unique customers are there?", "SELECT COUNT(DISTINCT customer_id) FROM shipments"),
    ("What is the total sales?", "SELECT SUM(sales) FROM shipments"),
    ("What is the total profit?", "SELECT SUM(order_profit_per_order) FROM shipments"),
    ("What is the overall profit margin percentage?", "SELECT SUM(order_profit_per_order)*100.0/SUM(sales) FROM shipments"),
    ("What is the net revenue after discounts?", "SELECT SUM(order_item_total) FROM shipments"),
    ("What is the average order value by sales?", "SELECT SUM(sales)/COUNT(DISTINCT order_id) FROM shipments"),
    ("What is the overall late delivery rate?", f"SELECT {LATE} FROM shipments WHERE {OK}"),
    ("Show total sales by market", "SELECT market, SUM(sales) FROM shipments GROUP BY market"),
    ("Show number of orders by customer segment", "SELECT customer_segment, COUNT(DISTINCT order_id) FROM shipments GROUP BY 1"),
    ("Show late delivery rate by shipping mode", f"SELECT shipping_mode, {LATE} FROM shipments WHERE {OK} GROUP BY 1"),
    ("Show late delivery rate by market", f"SELECT market, {LATE} FROM shipments WHERE {OK} GROUP BY 1"),
    ("Top 5 categories by total profit", "SELECT category_name, SUM(order_profit_per_order) p FROM shipments GROUP BY 1 ORDER BY p DESC LIMIT 5"),
    ("Top 10 products by sales", "SELECT product_name, SUM(sales) s FROM shipments GROUP BY 1 ORDER BY s DESC LIMIT 10"),
    ("Which 5 order countries have the lowest total profit?", "SELECT order_country, SUM(order_profit_per_order) p FROM shipments GROUP BY 1 ORDER BY p LIMIT 5"),
    ("Show total sales by year", f"SELECT {YEAR}, SUM(sales) FROM shipments GROUP BY 1"),
    ("Show monthly sales for 2017", f"SELECT {MONTH}, SUM(sales) FROM shipments WHERE {YEAR}='2017' GROUP BY 1"),
    ("How many orders were cancelled shipments?", "SELECT COUNT(DISTINCT order_id) FROM shipments WHERE delivery_status='Shipping canceled'"),
    ("Show profit margin percentage by department", "SELECT department_name, SUM(order_profit_per_order)*100.0/SUM(sales) FROM shipments GROUP BY 1"),
]


def same_value(expected, actual) -> bool:
    try:
        e, a = float(expected), float(actual)
        return abs(e - a) <= max(0.05, abs(e) * 0.0001)
    except (TypeError, ValueError):
        return str(expected) in str(actual)


def matches(expected: pd.DataFrame, actual: pd.DataFrame) -> bool:
    """Same row count, and every expected row appears in the agent result. Extra columns are allowed."""
    if len(expected) != len(actual):
        return False
    unused = actual.values.tolist()
    for row in expected.values.tolist():
        for i, other in enumerate(unused):
            if all(any(same_value(v, o) for o in other) for v in row):
                del unused[i]
                break
        else:
            return False
    return True


def ask_agent(question: str, api_key: str) -> str:
    state = {"question": question, "api_key": api_key, "db_path": DB,
             "table_name": "shipments", "schema": "", "error": "", "retries": 0, "sql": ""}
    while True:
        state.update(generate_sql_node(state))
        state.update(execute_sql_node(state))
        if not state["error"] or state["retries"] >= 3:
            return state["sql"]


def main():
    api_key = os.getenv("GEMINI_API_KEY") or getpass.getpass("Gemini API key (hidden): ")
    conn = sqlite3.connect(DB)
    report, passed, tested = [], 0, 0
    for number, (question, correct_sql) in enumerate(TESTS, start=1):
        sql = ""
        try:
            sql = ask_agent(question, api_key)
            expected = pd.read_sql_query(correct_sql, conn)
            try:
                status = "PASS" if matches(expected, pd.read_sql_query(sql, conn)) else "FAIL"
            except Exception:
                status = "FAIL"
            tested += 1
            passed += status == "PASS"
        except Exception as exc:
            status = f"ERROR ({str(exc)[:120]})"
        print(f"{number:2}. {status}  {question}")
        report.append(f"{number}. {status} | {question}\n{sql}\n")
        time.sleep(5)
    summary = f"Passed {passed} of {tested} tested (total questions: {len(TESTS)})"
    print(summary)
    with open("accuracy_results.txt", "w", encoding="utf-8") as f:
        f.write(summary + "\n\n" + "\n".join(report))


if __name__ == "__main__":
    main()
