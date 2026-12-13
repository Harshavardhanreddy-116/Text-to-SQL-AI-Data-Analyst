# AI Data Analyst: Multi-Agent Text-to-SQL

Ask business questions in plain English and get the SQL, the result table, a chart and a short
written insight. Four agents, connected with **LangGraph** and powered by **Google Gemini**, work
together, with safety guardrails so the model can never change the data.

```
question ─► Planner ─► SQL Writer ─► Validator ──ok──► Explainer ─► answer + chart
            (schema       ▲            │ guardrails
             retrieval)   └──error─────┘ + read-only run   (max 2 retries)
```

| Agent | Job |
|---|---|
| **Planner** | Picks the relevant tables (keyword + synonym schema retrieval, keeps foreign-key join partners) and writes a short query plan |
| **SQL Writer** | Writes one SQLite `SELECT`. On a retry it is shown its previous SQL and the exact error |
| **Validator** | Guardrails, then runs the query on a **read-only** connection with a timeout |
| **Explainer** | Turns the rows into a 2–3 sentence business answer and picks a chart (line for time series, bar for categories) |

## Guardrails
- Only a single `SELECT` / `WITH … SELECT` statement is allowed. `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `PRAGMA`, `ATTACH` and 15 more keywords are blocked (text inside quoted strings is ignored, so `status = 'Delete'` is fine).
- Multiple statements (`;`) are rejected.
- `LIMIT 200` is added when missing.
- The database is opened with `mode=ro`, so writes fail even if a guardrail were bypassed.
- A 10-second query timeout (SQLite progress handler).

## Data
Queries the 4-table retail database from the [Retail Sales Analytics](../retail-sales-analytics)
project: `customers` (8,000), `products` (167), `orders` (24,000), `order_items` (39,411), plus
the `sales` view. The data is synthetic.

## Benchmark: 50 questions with gold SQL
`benchmark/questions.json` has 50 questions (15 easy, 20 medium, 15 hard: window functions,
cohorts, Pareto, year-over-year growth), each with a hand-written gold query. A question passes
when the agent's result rows match the gold rows (**execution accuracy**). Two setups are compared:

- **baseline:** full schema in the prompt, no retries
- **full:** schema retrieval + self-correcting retries

| Mode | Accuracy | Easy | Medium | Hard | Median latency |
|---|---|---|---|---|---|
| baseline | _run the benchmark_ | | | | |
| full | _run the benchmark_ | | | | |

> Fill this table by running `python benchmark/evaluate.py` (needs a Gemini key). Only put
> numbers you actually measured on your resume.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env              # then put your GEMINI_API_KEY in .env

python cli.py "What is the revenue by product category?"
streamlit run app.py                                  # web UI   -> http://localhost:8501
uvicorn sqlagent.api:app --app-dir src --reload       # REST API -> http://localhost:8000/docs
python -m pytest -q                                   # 19 tests, no API key needed
python benchmark/evaluate.py                          # 50-question benchmark
```

**Docker**
```bash
docker build -t ai-data-analyst .
docker run -p 8000:8000 --env-file .env ai-data-analyst
```

**Google Colab:** `notebooks/run_in_colab.ipynb` runs the tests and the benchmark in the cloud.

### REST API
`POST /ask` with `{"question": "Top 5 cities by revenue"}` returns `sql`, `columns`, `rows`,
`answer`, `chart`, `attempts`, `latency_s`. Also `GET /health` and `GET /schema`.

## Tests (no API key needed)
A scripted `FakeLLM` stands in for Gemini, so CI can test the whole loop:
guardrails (8 attack queries blocked), the read-only connection, schema retrieval, the
error → retry → success path, giving up after repeated unsafe SQL, chart choice, the benchmark
matcher, all 50 gold queries, and the FastAPI endpoints. GitHub Actions runs them on every push
(`.github/workflows/ci.yml`).

## Note on running locally on Windows
If Windows **Smart App Control** blocks LangGraph's compiled dependency (`ormsgpack`), the agent
runs the same nodes and routing through a built-in sequential runner (`engine: "sequential"` in
the output). On Linux, Docker, Colab and CI, LangGraph is used, and CI checks this.

## Project structure
```
text-to-sql-agent/
├── src/sqlagent/
│   ├── agents.py            # planner, sql_writer, validator, explainer + routing
│   ├── graph.py             # LangGraph StateGraph (and fallback runner)
│   ├── guardrails.py        # SQL safety checks
│   ├── schema_retrieval.py  # pick relevant tables for the prompt
│   ├── db.py                # read-only SQLite access, schema description, timeout
│   ├── llm.py               # Gemini client + FakeLLM for tests
│   └── api.py               # FastAPI app
├── app.py                   # Streamlit UI
├── cli.py                   # terminal client
├── benchmark/               # 50 questions + evaluator
├── tests/                   # pytest suite
├── notebooks/               # Colab notebook
├── Dockerfile, .github/workflows/ci.yml
└── data/retail.db
```
