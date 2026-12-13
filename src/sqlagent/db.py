"""Read-only database access: schema description and safe query execution (SQLite)."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path


class QueryTimeout(Exception):
    pass


@dataclass
class Column:
    name: str
    type: str
    samples: list = field(default_factory=list)


@dataclass
class Table:
    name: str
    columns: list[Column]
    row_count: int
    foreign_keys: list[str] = field(default_factory=list)
    is_view: bool = False

    def describe(self) -> str:
        kind = "VIEW" if self.is_view else "TABLE"
        cols = []
        for c in self.columns:
            s = f"  - {c.name} {c.type}"
            if c.samples:
                s += "  e.g. " + ", ".join(repr(v) for v in c.samples)
            cols.append(s)
        fk = ("\n  foreign keys: " + "; ".join(self.foreign_keys)) if self.foreign_keys else ""
        return f"{kind} {self.name} ({self.row_count:,} rows)\n" + "\n".join(cols) + fk


class Database:
    def __init__(self, path: str | Path, timeout_s: float = 10.0):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Database not found: {self.path}")
        self.timeout_s = timeout_s
        self._schema: dict[str, Table] | None = None

    def connect(self) -> sqlite3.Connection:
        # mode=ro: the connection physically cannot write, even if a guardrail were bypassed.
        return sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)

    # ------------------------------------------------------------------ schema
    def schema(self) -> dict[str, Table]:
        if self._schema is not None:
            return self._schema
        tables: dict[str, Table] = {}
        with self.connect() as con:
            objs = con.execute(
                "SELECT name, type FROM sqlite_master WHERE type IN ('table','view') "
                "AND name NOT LIKE 'sqlite_%' ORDER BY type, name").fetchall()
            for name, kind in objs:
                cols = [Column(r[1], r[2] or "TEXT") for r in con.execute(f'PRAGMA table_info("{name}")')]
                for c in cols:  # a few distinct sample values help the LLM use exact spellings
                    if c.type.upper() in ("TEXT", "") and not c.name.endswith(("_date", "_name")):
                        vals = con.execute(
                            f'SELECT DISTINCT "{c.name}" FROM "{name}" WHERE "{c.name}" IS NOT NULL LIMIT 6'
                        ).fetchall()
                        c.samples = [v[0] for v in vals]
                fks = [f"{r[3]} -> {r[2]}.{r[4]}" for r in con.execute(f'PRAGMA foreign_key_list("{name}")')]
                n = con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                tables[name] = Table(name, cols, n, fks, kind == "view")
        self._schema = tables
        return tables

    def describe(self, table_names: list[str] | None = None) -> str:
        sch = self.schema()
        names = table_names or list(sch)
        return "\n\n".join(sch[n].describe() for n in names if n in sch)

    # ------------------------------------------------------------------ queries
    def run(self, sql: str) -> tuple[list[str], list[tuple]]:
        """Execute a validated SELECT with a wall-clock timeout."""
        con = self.connect()
        deadline = time.monotonic() + self.timeout_s

        def guard():
            return 1 if time.monotonic() > deadline else 0  # non-zero aborts the query

        con.set_progress_handler(guard, 10_000)
        try:
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            return cols, cur.fetchall()
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e).lower():
                raise QueryTimeout(f"Query exceeded {self.timeout_s:.0f}s timeout") from e
            raise
        finally:
            con.close()
