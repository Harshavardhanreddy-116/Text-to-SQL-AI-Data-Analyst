"""Multi-agent workflow built with LangGraph.

    planner -> sql_writer -> validator --ok--> explainer -> END
                   ^             |
                   +---error-----+   (up to max_retries, then -> failure -> END)

If LangGraph cannot be imported (e.g. a locked-down Windows machine where its compiled
dependencies are blocked), the same nodes and routing run through a small sequential
runner so the agent still works. Everywhere else LangGraph is used.
"""
from __future__ import annotations

import logging
import time
from functools import partial

from . import agents
from .agents import AgentState
from .db import Database
from .llm import LLM

log = logging.getLogger(__name__)

try:
    from langgraph.graph import END, StateGraph

    HAS_LANGGRAPH = True
except Exception:  # pragma: no cover - depends on the environment
    HAS_LANGGRAPH = False


def build_graph(llm: LLM, db: Database):
    g = StateGraph(AgentState)
    g.add_node("planner", partial(agents.planner, llm=llm, db=db))
    g.add_node("sql_writer", partial(agents.sql_writer, llm=llm))
    g.add_node("validator", partial(agents.validator, db=db))
    g.add_node("explainer", partial(agents.explainer, llm=llm))
    g.add_node("failure", agents.failure)
    g.set_entry_point("planner")
    g.add_edge("planner", "sql_writer")
    g.add_edge("sql_writer", "validator")
    g.add_conditional_edges("validator", agents.route_after_validation,
                            {"explainer": "explainer", "sql_writer": "sql_writer", "failure": "failure"})
    g.add_edge("explainer", END)
    g.add_edge("failure", END)
    return g.compile()


def _run_sequential(state: AgentState, llm: LLM, db: Database) -> AgentState:
    """Fallback runner with identical node order and routing."""
    state.update(agents.planner(state, llm, db))
    while True:
        state.update(agents.sql_writer(state, llm))
        state.update(agents.validator(state, db))
        nxt = agents.route_after_validation(state)
        if nxt == "explainer":
            state.update(agents.explainer(state, llm))
            return state
        if nxt == "failure":
            state.update(agents.failure(state))
            return state


class SQLAgent:
    def __init__(self, llm: LLM, db: Database, use_schema_retrieval: bool = True, max_retries: int = 2,
                 force_sequential: bool = False):
        self.llm, self.db = llm, db
        self.use_schema_retrieval, self.max_retries = use_schema_retrieval, max_retries
        self.engine = "sequential" if (force_sequential or not HAS_LANGGRAPH) else "langgraph"
        self.graph = build_graph(llm, db) if self.engine == "langgraph" else None
        if self.engine == "sequential" and not force_sequential:
            log.warning("LangGraph unavailable; using the sequential fallback runner.")

    def ask(self, question: str) -> AgentState:
        start = time.perf_counter()
        state: AgentState = {"question": question, "trace": [], "use_schema_retrieval": self.use_schema_retrieval,
                             "max_retries": self.max_retries}
        if self.graph is not None:
            result = self.graph.invoke(state)
        else:
            result = _run_sequential(state, self.llm, self.db)
        result["latency_s"] = round(time.perf_counter() - start, 2)
        result["engine"] = self.engine
        return result
