"""Tests that need no API key: guardrails, schema retrieval, the agent loop (with a fake LLM),
the benchmark matcher and the REST API. Run:  python -m pytest -q"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmark"))

from sqlagent import Database, FakeLLM, SQLAgent, validate_sql  # noqa: E402
from sqlagent.agents import choose_chart  # noqa: E402
from sqlagent.schema_retrieval import select_tables  # noqa: E402

DB = Database(ROOT / "data" / "retail.db")
PLAN = json.dumps({"plan": "use sales view"})


# ---------------------------------------------------------------- guardrails
@pytest.mark.parametrize("sql", [
    "DROP TABLE customers",
    "DELETE FROM orders",
    "UPDATE products SET unit_price = 0",
    "INSERT INTO customers VALUES (1)",
    "SELECT 1; DROP TABLE orders",
    "PRAGMA table_info(orders)",
    "ATTACH DATABASE 'x.db' AS x",
    "WITH x AS (SELECT 1) DELETE FROM orders",
])
def test_guardrails_block_writes(sql):
    assert not validate_sql(sql).ok


def test_guardrails_allow_select_and_add_limit():
    r = validate_sql("```sql\nSELECT category FROM products\n```")
    assert r.ok and r.sql.endswith("LIMIT 200")
    assert validate_sql("SELECT * FROM orders LIMIT 5").sql.count("LIMIT") == 1


def test_guardrails_ignore_keywords_inside_strings():
    assert validate_sql("SELECT COUNT(*) FROM orders WHERE status = 'Delete me; drop'").ok


def test_database_connection_is_read_only():
    con = DB.connect()
    with pytest.raises(Exception):
        con.execute("CREATE TABLE hack (x INT)")
    con.close()


# ---------------------------------------------------------- schema retrieval
def test_schema_retrieval_picks_relevant_tables():
    assert "orders" in select_tables(DB, "What is the cancellation rate by payment method?")
    assert "sales" in select_tables(DB, "Revenue by category in 2025")
    assert "customers" in select_tables(DB, "Which city has the most customers?")


# --------------------------------------------------------------- agent loop
def test_agent_happy_path():
    llm = FakeLLM([PLAN, "```sql\nSELECT category, ROUND(SUM(net_revenue),0) AS revenue FROM sales "
                         "GROUP BY category ORDER BY revenue DESC\n```", "Electronics leads revenue."])
    r = SQLAgent(llm, DB, force_sequential=True).ask("Revenue by category?")
    assert r["attempts"] == 1 and not r["error"]
    assert r["columns"] == ["category", "revenue"] and len(r["rows"]) == 6
    assert r["chart"] == {"type": "bar", "x": "category", "y": "revenue"}
    assert r["answer"] == "Electronics leads revenue."


def test_agent_retries_after_sql_error():
    llm = FakeLLM([PLAN, "SELECT revenue FROM no_such_table", "SELECT COUNT(*) AS n FROM orders", "24,000 orders."])
    r = SQLAgent(llm, DB, force_sequential=True).ask("How many orders?")
    assert r["attempts"] == 2 and r["rows"] == [[24000]]
    assert "no such table" in llm.prompts[2]  # the error was fed back to the SQL writer


def test_agent_blocks_destructive_sql_and_gives_up():
    llm = FakeLLM([PLAN, "DROP TABLE orders", "DELETE FROM orders", "DROP TABLE customers"])
    r = SQLAgent(llm, DB, max_retries=2, force_sequential=True).ask("Delete everything")
    assert "could not answer" in r["answer"].lower() and r["attempts"] == 3


def test_chart_choice():
    assert choose_chart(["order_month", "revenue"], [["2025-01", 10.0], ["2025-02", 12.0]])["type"] == "line"
    assert choose_chart(["n"], [[1]]) is None


# ----------------------------------------------------------- benchmark matcher
def test_benchmark_matcher():
    from evaluate import results_match
    assert results_match([("A", 10)], [(10.0, "a")], ordered=False)          # column order ignored
    assert results_match([("A", 10)], [("A", 10, 99)], ordered=False)        # extra columns allowed
    assert not results_match([("A", 10)], [("A", 11000)], ordered=False)
    assert not results_match([("A",), ("B",)], [("B",), ("A",)], ordered=True)


def test_all_gold_queries_run():
    qs = json.loads((ROOT / "benchmark" / "questions.json").read_text(encoding="utf-8"))
    assert len(qs) == 50
    for q in qs:
        assert DB.run(q["gold"])[1], q["id"]


# ----------------------------------------------------------------- REST API
def test_api_with_fake_llm():
    from fastapi.testclient import TestClient
    from sqlagent import api

    fake = FakeLLM([PLAN, "SELECT COUNT(*) AS customers FROM customers", "There are 8,000 customers."])
    api.app.dependency_overrides[api.get_agent] = lambda: SQLAgent(fake, DB, force_sequential=True)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert "sales" in client.get("/schema").json()
    body = client.post("/ask", json={"question": "How many customers?"}).json()
    assert body["rows"] == [[8000]] and body["answer"].startswith("There are")
    api.app.dependency_overrides.clear()
