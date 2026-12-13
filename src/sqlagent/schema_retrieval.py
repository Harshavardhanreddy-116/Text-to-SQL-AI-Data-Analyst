"""Schema retrieval: send the LLM only the tables relevant to the question.

Large databases do not fit in a prompt, and irrelevant tables make the model join the
wrong things. We score each table by keyword overlap between the question and the
table's name, columns, sample values and a small synonym list, then always keep
tables linked by foreign keys so joins stay possible.
"""
from __future__ import annotations

import re

from .db import Database

# Business words that do not appear literally in column names.
SYNONYMS = {
    "revenue": ["sales", "net_revenue", "unit_price", "quantity"],
    "sales": ["sales", "net_revenue"],
    "profit": ["gross_profit", "unit_cost", "sales"],
    "margin": ["gross_profit", "net_revenue", "sales"],
    "customer": ["customers", "customer_id"],
    "customers": ["customers", "customer_id"],
    "buyer": ["customers"],
    "city": ["customers", "city"],
    "region": ["customers", "region"],
    "state": ["customers", "state"],
    "product": ["products", "product_name"],
    "products": ["products"],
    "item": ["products", "order_items"],
    "category": ["products", "category", "sales"],
    "brand": ["products"],
    "order": ["orders", "order_id"],
    "orders": ["orders"],
    "cancel": ["orders", "status"],
    "cancelled": ["orders", "status"],
    "cancellation": ["orders", "status"],
    "return": ["orders", "status"],
    "returned": ["orders", "status"],
    "payment": ["orders", "payment_method"],
    "upi": ["orders", "payment_method"],
    "cod": ["orders", "payment_method"],
    "channel": ["orders", "channel"],
    "app": ["orders", "channel"],
    "discount": ["order_items", "discount_pct", "sales"],
    "quantity": ["order_items", "quantity"],
    "units": ["order_items", "quantity", "sales"],
    "month": ["orders", "order_date", "sales"],
    "monthly": ["sales", "order_month"],
    "year": ["orders", "order_date"],
    "signup": ["customers", "signup_date"],
    "segment": ["customers", "segment"],
    "premium": ["customers", "segment"],
}

WORD = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> set[str]:
    toks = set(WORD.findall(text.lower()))
    return toks | {t.rstrip("s") for t in toks}


def rank_tables(db: Database, question: str) -> list[tuple[str, float]]:
    q = _tokens(question)
    expanded = set(q)
    for t in q:
        expanded.update(SYNONYMS.get(t, []))
    scores = []
    for name, table in db.schema().items():
        vocab = {name, name.rstrip("s")}
        for c in table.columns:
            vocab.add(c.name)
            vocab.update(c.name.split("_"))
            vocab.update(str(s).lower() for s in c.samples)
        score = sum(2.0 if tok == name or tok == name.rstrip("s") else 1.0 for tok in expanded if tok in vocab)
        scores.append((name, score))
    return sorted(scores, key=lambda x: -x[1])


def select_tables(db: Database, question: str, max_tables: int = 4) -> list[str]:
    ranked = [n for n, s in rank_tables(db, question) if s > 0][:max_tables]
    if not ranked:
        return list(db.schema())  # nothing matched: fall back to the full schema
    # keep join partners reachable through foreign keys
    sch = db.schema()
    for name in list(ranked):
        for fk in sch[name].foreign_keys:
            target = fk.split("->")[1].strip().split(".")[0]
            if target not in ranked:
                ranked.append(target)
    return ranked
