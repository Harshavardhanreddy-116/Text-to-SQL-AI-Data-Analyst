"""Execution-accuracy benchmark for the Text-to-SQL agent.

A question counts as correct when the agent's SQL returns the same rows as the gold SQL
(numbers rounded, row order compared only when the question implies an order, and extra
columns in the agent's answer allowed).

Usage (needs GEMINI_API_KEY):
    python benchmark/evaluate.py                  # compare baseline vs full agent
    python benchmark/evaluate.py --mode full --limit 10
Writes benchmark/results_<mode>.json and prints a summary table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from sqlagent import Database, GeminiLLM, SQLAgent  # noqa: E402

QUESTIONS = json.loads((ROOT / "benchmark" / "questions.json").read_text(encoding="utf-8"))
MODES = {
    # baseline: whole schema in the prompt, no retry on errors
    "baseline": dict(use_schema_retrieval=False, max_retries=0),
    # full: schema retrieval + self-correcting retries
    "full": dict(use_schema_retrieval=True, max_retries=2),
}


def _norm(v):
    if isinstance(v, float):
        return round(v, 0) if abs(v) >= 100 else round(v, 1)
    if isinstance(v, int):
        return float(v)
    return str(v).strip().lower() if v is not None else None


def _row_matches(gold_row, pred_row) -> bool:
    pred = [_norm(v) for v in pred_row]
    for g in (_norm(v) for v in gold_row):
        if g in pred:
            pred.remove(g)
            continue
        if isinstance(g, float) and any(isinstance(p, float) and abs(p - g) <= max(1.0, abs(g) * 0.001) for p in pred):
            continue
        return False
    return True


def results_match(gold_rows, pred_rows, ordered: bool) -> bool:
    if len(gold_rows) != len(pred_rows):
        return False
    if not ordered:
        key = lambda r: json.dumps([_norm(v) for v in r], default=str)  # noqa: E731
        gold_rows, pred_rows = sorted(gold_rows, key=key), sorted(pred_rows, key=key)
        # unordered: greedy matching so column order / extra columns do not matter
        remaining = list(pred_rows)
        for g in gold_rows:
            hit = next((p for p in remaining if _row_matches(g, p)), None)
            if hit is None:
                return False
            remaining.remove(hit)
        return True
    return all(_row_matches(g, p) for g, p in zip(gold_rows, pred_rows))


def run(mode: str, limit: int | None, db: Database, llm) -> dict:
    agent = SQLAgent(llm, db, **MODES[mode])
    rows_out, correct = [], 0
    by_level: dict[str, list[int]] = {}
    for q in QUESTIONS[:limit]:
        _, gold = db.run(q["gold"])
        if q.get("filter_prefix"):
            gold = [r for r in gold if str(r[0]).startswith(q["filter_prefix"])]
        t0 = time.perf_counter()
        try:
            r = agent.ask(q["question"])
            pred = r.get("rows", [])
            if q.get("filter_prefix"):
                pred = [p for p in pred if str(p[0]).startswith(q["filter_prefix"])]
            ok = not r.get("error") and results_match(gold, pred, q.get("ordered", False))
            attempts, sql, err = r.get("attempts", 0), r.get("sql"), r.get("error", "")
        except Exception as e:  # API errors count as wrong
            ok, attempts, sql, err = False, 0, None, f"{type(e).__name__}: {e}"
        correct += ok
        by_level.setdefault(q["level"], []).append(int(ok))
        rows_out.append({"id": q["id"], "level": q["level"], "correct": ok, "attempts": attempts,
                         "latency_s": round(time.perf_counter() - t0, 2), "sql": sql, "error": err})
        print(f"[{mode}] Q{q['id']:>2} {'PASS' if ok else 'FAIL'}  ({attempts} attempt(s))")
    n = len(rows_out)
    summary = {
        "mode": mode, "questions": n, "correct": correct, "accuracy_pct": round(100 * correct / n, 1),
        "by_level_pct": {k: round(100 * sum(v) / len(v), 1) for k, v in by_level.items()},
        "median_latency_s": sorted(r["latency_s"] for r in rows_out)[n // 2],
        "questions_needing_retry": sum(r["attempts"] > 1 for r in rows_out),
    }
    (ROOT / "benchmark" / f"results_{mode}.json").write_text(
        json.dumps({"summary": summary, "results": rows_out}, indent=2), encoding="utf-8")
    return summary


def main():
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "full", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    db, llm = Database(ROOT / "data" / "retail.db"), GeminiLLM()
    modes = ["baseline", "full"] if args.mode == "both" else [args.mode]
    summaries = [run(m, args.limit, db, llm) for m in modes]
    print("\n| Mode | Accuracy | Easy | Medium | Hard | Median latency |")
    print("|---|---|---|---|---|---|")
    for s in summaries:
        lv = s["by_level_pct"]
        print(f"| {s['mode']} | {s['accuracy_pct']}% ({s['correct']}/{s['questions']}) | {lv.get('easy', '-')}% | "
              f"{lv.get('medium', '-')}% | {lv.get('hard', '-')}% | {s['median_latency_s']} s |")


if __name__ == "__main__":
    main()
