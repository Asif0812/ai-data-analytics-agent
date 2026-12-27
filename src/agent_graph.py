import os
import re
from typing import TypedDict
import pandas as pd
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.db_utils import DEFAULT_DB_PATH, get_db_schema, execute_safe_sql
from src.prompts import (
    SQL_SYSTEM_PROMPT,
    FIX_SQL_PROMPT,
    INSIGHT_SYSTEM_PROMPT,
    CHART_TYPE_PROMPT,
    FOLLOWUP_PROMPT,
)


class AgentState(TypedDict):
    question: str
    api_key: str
    db_path: str
    table_name: str
    schema: str
    sql: str
    error: str
    retries: int
    rows_preview: str
    row_count: int
    columns: list[str]
    chart_type: str
    followups: list[str]
    answer: str


def _llm(api_key: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0,
    )


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "\n".join(parts)
    return str(content)


def _clean_sql(text) -> str:
    cleaned = _content_to_text(text).strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', cleaned)
    return cleaned


def _choose_chart_type(llm: ChatGoogleGenerativeAI, question: str, columns: list[str], rows: int) -> str:
    if rows == 0 or not columns:
        return "none"
    try:
        prompt = f"Question: {question}\nColumns: {columns}\nRow count: {rows}"
        resp = llm.invoke([SystemMessage(content=CHART_TYPE_PROMPT), HumanMessage(content=prompt)])
        choice = _content_to_text(resp.content).strip().lower()
        return choice if choice in {"line", "bar", "pie", "scatter", "none"} else "bar"
    except Exception:
        return "bar"


def _generate_followups(llm: ChatGoogleGenerativeAI, question: str, answer: str) -> list[str]:
    try:
        prompt = f"Question: {question}\nAnswer: {answer[:800]}"
        resp = llm.invoke([SystemMessage(content=FOLLOWUP_PROMPT), HumanMessage(content=prompt)])
        lines = [
            ln.lstrip("-*0123456789. ").strip()
            for ln in _content_to_text(resp.content).splitlines()
            if ln.strip()
        ]
        return lines[:3]
    except Exception:
        return []


def generate_sql_node(state: AgentState) -> dict:
    db_path = state.get("db_path") or str(DEFAULT_DB_PATH)
    table_name = state.get("table_name") or "shipments"
    schema = state.get("schema") or get_db_schema(db_path=db_path, table_name=table_name)
    llm = _llm(state["api_key"])

    if state.get("error"):
        prompt = (
            f"Schema:\n{schema}\n\n"
            f"Question: {state['question']}\n\n"
            f"Failed SQL:\n{state['sql']}\n\n"
            f"Error:\n{state['error']}"
        )
        msgs = [SystemMessage(content=FIX_SQL_PROMPT), HumanMessage(content=prompt)]
    else:
        prompt = f"Schema:\n{schema}\n\nQuestion: {state['question']}"
        msgs = [SystemMessage(content=SQL_SYSTEM_PROMPT), HumanMessage(content=prompt)]

    resp = llm.invoke(msgs)
    return {"schema": schema, "sql": _clean_sql(resp.content)}


def execute_sql_node(state: AgentState) -> dict:
    db_path = state.get("db_path") or str(DEFAULT_DB_PATH)
    df, err = execute_safe_sql(state["sql"], db_path=db_path)
    if err:
        return {"error": err, "retries": state.get("retries", 0) + 1}

    df = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    preview = df.head(30).to_string(index=False) if not df.empty else "No rows returned."
    return {
        "error": "",
        "rows_preview": preview,
        "row_count": len(df),
        "columns": list(df.columns),
    }


def route_after_exec(state: AgentState) -> str:
    if state.get("error") and state.get("retries", 0) < 3:
        return "retry"
    return "answer"


def answer_node(state: AgentState) -> dict:
    if state.get("error") and not state.get("rows_preview"):
        return {
            "answer": f"The query still failed after 3 attempts: `{state['error']}`. Please rephrase the question more specifically.",
            "chart_type": "none",
            "followups": [],
        }

    llm = _llm(state["api_key"])
    prompt = (
        f"Question: {state['question']}\n"
        f"SQL: {state['sql']}\n"
        f"Total rows: {state.get('row_count', 0)}\n"
        f"Preview:\n{state.get('rows_preview', '')}"
    )
    resp = llm.invoke([SystemMessage(content=INSIGHT_SYSTEM_PROMPT), HumanMessage(content=prompt)])
    answer_text = _content_to_text(resp.content)
    chart_type = _choose_chart_type(
        llm,
        state["question"],
        state.get("columns", []),
        state.get("row_count", 0),
    )
    followups = _generate_followups(llm, state["question"], answer_text)
    return {
        "answer": answer_text,
        "chart_type": chart_type,
        "followups": followups,
    }


def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("generate_sql", generate_sql_node)
    graph.add_node("execute_sql", execute_sql_node)
    graph.add_node("answer", answer_node)

    graph.set_entry_point("generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_conditional_edges(
        "execute_sql",
        route_after_exec,
        {"retry": "generate_sql", "answer": "answer"},
    )
    graph.add_edge("answer", END)
    return graph.compile()


def run_agent(
    question: str,
    api_key: str,
    db_path: str = str(DEFAULT_DB_PATH),
    table_name: str = "shipments",
) -> AgentState:
    key = api_key.strip() or os.getenv("GEMINI_API_KEY", "")
    app = build_agent()
    init_state: AgentState = {
        "question": question,
        "api_key": key,
        "db_path": db_path,
        "table_name": table_name,
        "schema": "",
        "sql": "",
        "error": "",
        "retries": 0,
        "rows_preview": "",
        "row_count": 0,
        "columns": [],
        "chart_type": "bar",
        "followups": [],
        "answer": "",
    }
    return app.invoke(init_state)