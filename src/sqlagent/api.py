"""REST API (FastAPI).

Run:  uvicorn sqlagent.api:app --app-dir src --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .db import Database
from .graph import SQLAgent
from .llm import GeminiLLM

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("DATABASE_PATH", ROOT / "data" / "retail.db"))

app = FastAPI(title="AI Data Analyst: Text-to-SQL", version="1.0.0",
              description="Ask business questions in plain English; get SQL, results and an insight.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["Top 5 categories by revenue in 2025"])


class AskResponse(BaseModel):
    question: str
    sql: str | None
    columns: list[str]
    rows: list[list]
    answer: str
    chart: dict | None
    attempts: int
    latency_s: float
    engine: str


@lru_cache
def get_db() -> Database:
    return Database(DB_PATH)


@lru_cache
def get_agent() -> SQLAgent:
    return SQLAgent(GeminiLLM(), get_db())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/schema")
def schema(db: Database = Depends(get_db)):
    return {name: [c.name for c in t.columns] for name, t in db.schema().items()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, agent: SQLAgent = Depends(get_agent)):
    try:
        r = agent.ask(req.question)
    except RuntimeError as e:  # e.g. missing API key
        raise HTTPException(status_code=503, detail=str(e)) from e
    return AskResponse(question=req.question, sql=r.get("sql"), columns=r.get("columns", []),
                       rows=r.get("rows", [])[:200], answer=r.get("answer", ""), chart=r.get("chart"),
                       attempts=r.get("attempts", 0), latency_s=r.get("latency_s", 0.0), engine=r["engine"])
