"""Tools the agent can call. Each is a plain Python function with type hints and a docstring,
so Gemini's automatic function calling can read its schema directly.

Note: this module deliberately does NOT use `from __future__ import annotations`. That turns
type hints into strings, and the SDK's argument check (isinstance) fails on them under Python 3.9.

Safety: run_sql is read-only. It opens DuckDB in read-only mode, accepts one SELECT/WITH
statement, blocks write keywords, and caps rows returned.
"""
import re

import duckdb

from .config import Settings
from .index import VectorIndex

MAX_ROWS = 50
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|copy|install|load|pragma|export|call|set)\b", re.I)

SCHEMA_HINT = """Table campaign_daily(date DATE, channel VARCHAR, campaign VARCHAR, spend DECIMAL,
impressions BIGINT, clicks BIGINT, conversions DOUBLE, revenue DECIMAL).
Channels: 'Google Search', 'Meta', 'TikTok', 'Programmatic (DV360)', 'CTV'. Dates: 2026-09-01 to 2026-11-29."""


class SqlNotAllowed(ValueError):
    pass


def check_sql(sql: str) -> str:
    """Return the cleaned query if it is a single read-only SELECT, else raise SqlNotAllowed."""
    q = sql.strip().rstrip(";").strip()
    if ";" in q:
        raise SqlNotAllowed("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", q, re.I):
        raise SqlNotAllowed("Only SELECT queries are allowed.")
    if _FORBIDDEN.search(q):
        raise SqlNotAllowed("The query contains a keyword that could change data.")
    return q


def make_tools(index: VectorIndex, settings: Settings):
    """Bind the tools to this index and database, and return them as plain functions."""

    def search_docs(query: str) -> list:
        """Search Northpeak's marketing knowledge base (KPI definitions, measurement plan, QA incident log,
        creative tests, channel playbooks, holiday plan, weekly reports). Returns passages with their source file."""
        return [{"source": h.chunk.source, "section": h.chunk.heading, "text": h.chunk.text, "score": round(h.score, 3)}
                for h in index.search(query, k=settings.top_k)]

    def run_sql(query: str) -> dict:
        """Run ONE read-only SQL SELECT against the DuckDB table campaign_daily(date, channel, campaign, spend,
        impressions, clicks, conversions, revenue). Use it for numbers: spend, CPA = spend/conversions,
        ROAS = revenue/spend, by channel or date range. Returns column names and up to 50 rows."""
        q = check_sql(query)
        con = duckdb.connect(str(settings.db_path), read_only=True)
        try:
            cur = con.execute(f"select * from ({q}) limit {MAX_ROWS}")
            cols = [d[0] for d in cur.description]
            rows = [[_jsonable(v) for v in r] for r in cur.fetchall()]
        finally:
            con.close()
        return {"columns": cols, "rows": rows}

    def get_kpi_definition(kpi: str) -> str:
        """Look up the official definition of a KPI such as CPA, ROAS, CTR, pacing or MER."""
        hits = index.search(f"{kpi} definition", k=3, source_prefix="kpi_definitions")
        for h in hits:
            if kpi.lower() in h.chunk.heading.lower():
                return f"{h.chunk.heading}: {h.chunk.text}"
        return hits[0].chunk.text if hits else "No definition found."

    return [search_docs, run_sql, get_kpi_definition]


def _jsonable(v):
    if isinstance(v, (int, float, str)) or v is None:
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)
