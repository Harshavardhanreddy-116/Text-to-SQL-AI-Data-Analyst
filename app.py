"""Streamlit UI for the AI Data Analyst.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from sqlagent import Database, GeminiLLM, SQLAgent  # noqa: E402

EXAMPLES = [
    "What is the revenue by product category, highest first?",
    "What is the monthly revenue in 2025?",
    "Which 5 cities generate the most revenue?",
    "What is the cancellation rate for each payment method?",
    "What percentage of total revenue comes from the top 10% of customers?",
]

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")
st.title("📊 AI Data Analyst: ask your sales data anything")
st.caption("Multi-agent Text-to-SQL: planner → SQL writer → validator (guardrails + retries) → explainer")


@st.cache_resource
def get_agent():
    return SQLAgent(GeminiLLM(), Database(ROOT / "data" / "retail.db"))


with st.sidebar:
    st.subheader("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex
    st.divider()
    st.subheader("Database")
    db = Database(ROOT / "data" / "retail.db")
    for name, t in db.schema().items():
        st.markdown(f"**{name}** ({t.row_count:,} rows)  \n" + ", ".join(c.name for c in t.columns))

question = st.text_input("Your question", key="q", placeholder="e.g. Top 5 products by revenue in 2025")
if st.button("Ask", type="primary") and question:
    try:
        agent = get_agent()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    with st.spinner("Agents at work…"):
        r = agent.ask(question)
    st.subheader("Answer")
    st.write(r.get("answer", ""))
    rows, cols = r.get("rows", []), r.get("columns", [])
    if rows:
        data = [dict(zip(cols, row)) for row in rows]
        chart = r.get("chart")
        if chart:
            series = {chart["x"]: [d[chart["x"]] for d in data], chart["y"]: [d[chart["y"]] for d in data]}
            (st.line_chart if chart["type"] == "line" else st.bar_chart)(series, x=chart["x"], y=chart["y"])
        st.dataframe(data, use_container_width=True)
    with st.expander("SQL and agent trace"):
        st.code(r.get("sql") or "", language="sql")
        st.write(f"Attempts: {r.get('attempts')} · Latency: {r.get('latency_s')} s · Engine: {r.get('engine')}")
        st.write(r.get("trace"))
