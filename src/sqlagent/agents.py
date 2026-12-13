"""The four agents (graph nodes). Each takes the shared state dict and returns updates.

planner   -> picks relevant tables (schema retrieval) and writes a short query plan
sql_writer -> writes one SQLite SELECT, using the previous error on a retry
validator -> guardrails + read-only execution; records any error for the retry loop
explainer -> turns the result rows into a short business answer and a chart spec
"""
from __future__ import annotations

from typing import Any, TypedDict

from .db import Database, QueryTimeout
from .guardrails import extract_sql, validate_sql
from .llm import LLM, parse_json
from .schema_retrieval import select_tables


class AgentState(TypedDict, total=False):
    question: str
    tables: list[str]
    schema_text: str
    plan: str
    sql: str
    attempts: int
    error: str
    columns: list[str]
    rows: list[list[Any]]
    answer: str
    chart: dict | None
    trace: list[str]
    # settings
    use_schema_retrieval: bool
    max_retries: int


DB_RULES = """Rules:
- SQLite dialect. Dates are TEXT 'YYYY-MM-DD'; use substr(order_date,1,7) for months, substr(order_date,1,4) for years.
- For revenue, profit, units or anything about delivered sales, use the view `sales`
  (columns: net_revenue, gross_profit, quantity, order_month, category, ...). It already
  excludes cancelled/returned orders. Use the `orders` table for order status questions.
- Use exact category / status / payment spellings from the schema examples.
- Return ONE SELECT statement only. No INSERT/UPDATE/DELETE/DDL. Round money to 0 decimals."""


def planner(state: AgentState, llm: LLM, db: Database) -> AgentState:
    q = state["question"]
    tables = select_tables(db, q) if state.get("use_schema_retrieval", True) else list(db.schema())
    schema_text = db.describe(tables)
    prompt = f"""You are a senior data analyst planning a SQL query.

Database schema (relevant part):
{schema_text}

Question: {q}

Reply as JSON: {{"plan": "<2-4 short steps: tables, joins, filters, grouping, ordering>"}}"""
    try:
        plan = parse_json(llm.complete(prompt, json_mode=True)).get("plan", "")
    except Exception:  # a bad plan should not stop the pipeline
        plan = ""
    return {"tables": tables, "schema_text": schema_text, "plan": plan, "attempts": 0, "error": "",
            "trace": state.get("trace", []) + [f"planner: tables={tables}"]}


def sql_writer(state: AgentState, llm: LLM) -> AgentState:
    retry = ""
    if state.get("error"):
        retry = f"""
Your previous query failed. Fix it.
Previous SQL:
{state.get('sql', '')}
Error: {state['error']}
"""
    prompt = f"""You write correct SQLite queries for business questions.

Schema:
{state['schema_text']}

{DB_RULES}

Plan: {state.get('plan') or '(none)'}
Question: {state['question']}
{retry}
Return only the SQL inside a ```sql code block."""
    sql = extract_sql(llm.complete(prompt))
    n = state.get("attempts", 0) + 1
    return {"sql": sql, "attempts": n, "trace": state["trace"] + [f"sql_writer (attempt {n})"]}


def validator(state: AgentState, db: Database) -> AgentState:
    check = validate_sql(state["sql"])
    if not check.ok:
        return {"error": f"Guardrail: {check.reason}", "trace": state["trace"] + [f"validator: blocked ({check.reason})"]}
    try:
        cols, rows = db.run(check.sql)
    except QueryTimeout as e:
        return {"error": str(e), "trace": state["trace"] + ["validator: timeout"]}
    except Exception as e:  # SQL error -> goes back to sql_writer
        return {"error": f"{type(e).__name__}: {e}", "trace": state["trace"] + [f"validator: error ({e})"]}
    return {"sql": check.sql, "columns": cols, "rows": [list(r) for r in rows], "error": "",
            "trace": state["trace"] + [f"validator: ok ({len(rows)} rows)"]}


def choose_chart(columns: list[str], rows: list[list[Any]]) -> dict | None:
    """Pick a simple chart: line for time series, bar for category vs number."""
    if not rows or len(columns) < 2 or len(rows) > 60:
        return None
    first = [r[0] for r in rows]
    numeric = [i for i, c in enumerate(columns) if all(isinstance(r[i], (int, float)) for r in rows)]
    numeric = [i for i in numeric if i != 0]
    if not numeric:
        return None
    y = numeric[0]
    is_time = all(isinstance(v, str) and len(v) >= 4 and v[:4].isdigit() for v in first)
    return {"type": "line" if is_time else "bar", "x": columns[0], "y": columns[y]}


def explainer(state: AgentState, llm: LLM) -> AgentState:
    rows = state.get("rows", [])
    preview = "\n".join(str(r) for r in rows[:25])
    prompt = f"""Question: {state['question']}
SQL used:
{state['sql']}
Result columns: {state.get('columns')}
First rows:
{preview}

Answer the question for a business manager in 2-3 sentences, quoting the key numbers
(use ₹ for money). Do not mention SQL. If the result is empty, say no data matched."""
    answer = llm.complete(prompt).strip()
    return {"answer": answer, "chart": choose_chart(state.get("columns", []), rows),
            "trace": state["trace"] + ["explainer"]}


def failure(state: AgentState) -> AgentState:
    return {"answer": f"Sorry, I could not answer that safely. Last error: {state.get('error')}",
            "chart": None, "trace": state["trace"] + ["failed"]}


def route_after_validation(state: AgentState) -> str:
    if not state.get("error"):
        return "explainer"
    if state.get("attempts", 0) <= state.get("max_retries", 2):
        return "sql_writer"
    return "failure"
