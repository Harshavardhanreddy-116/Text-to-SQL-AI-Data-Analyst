"""SQL safety guardrails.

The agent may only run a single read-only SELECT (or WITH ... SELECT) statement.
These checks run on every generated query *before* it touches the database, and the
database connection itself is opened read-only as a second line of defence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

BLOCKED_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "TRUNCATE",
    "ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX", "GRANT", "REVOKE", "MERGE",
    "UPSERT", "COPY", "EXEC", "EXECUTE", "CALL", "LOAD_EXTENSION",
)
DEFAULT_ROW_LIMIT = 200


@dataclass
class GuardrailResult:
    ok: bool
    sql: str
    reason: str = ""


def strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def _strip_string_literals(sql: str) -> str:
    """Remove quoted text so keywords inside values (e.g. 'Delivered') are not flagged."""
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def extract_sql(text: str) -> str:
    """Pull SQL out of an LLM reply that may wrap it in ```sql fences or add prose."""
    fence = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1)
    return text.strip().rstrip(";").strip()


def validate_sql(sql: str, row_limit: int = DEFAULT_ROW_LIMIT) -> GuardrailResult:
    cleaned = strip_comments(extract_sql(sql)).strip()
    if not cleaned:
        return GuardrailResult(False, sql, "Empty query.")

    body = _strip_string_literals(cleaned)
    if ";" in body:
        return GuardrailResult(False, cleaned, "Only one SQL statement is allowed.")

    first_word = body.split(None, 1)[0].upper()
    if first_word not in ("SELECT", "WITH"):
        return GuardrailResult(False, cleaned, f"Only SELECT queries are allowed (got {first_word}).")

    upper = body.upper()
    for kw in BLOCKED_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper):
            return GuardrailResult(False, cleaned, f"Blocked keyword: {kw}.")

    if not re.search(r"\bLIMIT\s+\d+", upper):
        cleaned = f"{cleaned}\nLIMIT {row_limit}"
    return GuardrailResult(True, cleaned)
