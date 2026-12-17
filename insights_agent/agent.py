"""The agent: an LLM that decides which tools to call, calls them, and answers from the results.

GeminiAgent  - Gemini with automatic function calling (google-genai). The model sees each tool's
               signature and docstring, chooses calls, gets results back, and writes the answer.
OfflineAgent - a transparent rule-based stand-in with the same tools and the same trace format,
               so the pipeline, tools and tests run without an API key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Settings, gemini_client, generate_with_fallback
from .index import VectorIndex
from .rag import Answer, answer as rag_answer
from .tools import SCHEMA_HINT, make_tools

AGENT_INSTRUCTIONS = f"""You are Northpeak Outdoor's marketing analytics agent.
Use tools instead of guessing:
- run_sql for any number (spend, conversions, CPA, ROAS) from the database. {SCHEMA_HINT}
- search_docs for targets, plans, test results, incidents and context behind the numbers.
- get_kpi_definition when a metric's definition matters.
Before giving any Meta CPA for October 14-16, 2026, check the QA incident log: a pixel double-fire inflated it.
Only report numbers that a run_sql result actually returned. Select every number you plan to report
(for example spend, conversions and CPA together) in one query. Never compute or estimate a number yourself.
If a tool returns an error, fix the query once; if it still fails, say so instead of guessing.
Cite document sources by file name and say which numbers came from SQL. Keep the answer under 150 words."""


@dataclass
class AgentResult:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    mode: str = "offline"


class GeminiAgent:
    def __init__(self, index: VectorIndex, settings: Settings):
        self.index, self.settings = index, settings
        self.tools = make_tools(index, settings)

    def ask(self, question: str) -> AgentResult:
        from google.genai import types

        client = gemini_client(self.settings)
        resp, model_used = generate_with_fallback(
            client, self.settings,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=AGENT_INSTRUCTIONS,
                tools=self.tools,  # automatic function calling
                automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=6),
                temperature=0.1,
            ),
        )
        calls = []
        for content in resp.automatic_function_calling_history or []:
            for part in content.parts or []:
                if part.function_call:
                    calls.append({"tool": part.function_call.name, "args": dict(part.function_call.args or {})})
                elif part.function_response:
                    # Attach what the tool returned (or its error) to the first call of that tool still
                    # waiting for a result; Gemini can call several tools at once, then answer them in order.
                    out = str(dict(part.function_response.response or {}))
                    name = getattr(part.function_response, "name", None)
                    waiting = [c for c in calls if "result" not in c and (name is None or c["tool"] == name)]
                    if waiting:
                        waiting[0]["result"] = out if len(out) <= 300 else out[:300] + "..."
        text = "".join(p.text for p in (resp.candidates[0].content.parts or []) if getattr(p, "text", None)) \
            if resp.candidates else resp.text  # skips non-text parts (thought signatures) without a warning
        return AgentResult(text, calls, mode=f"gemini ({model_used})")


CHANNEL_WORDS = {"google": "Google Search", "search": "Google Search", "meta": "Meta", "facebook": "Meta",
                 "tiktok": "TikTok", "programmatic": "Programmatic (DV360)", "dv360": "Programmatic (DV360)",
                 "ctv": "CTV"}
MONTHS = {"september": ("2026-09-01", "2026-09-30"), "october": ("2026-10-01", "2026-10-31"),
          "november": ("2026-11-01", "2026-11-29")}


class OfflineAgent:
    """Routes a question to tools with simple rules, then composes the answer.
    It is deliberately simple; the point is the tool layer, the guardrails and the trace."""

    def __init__(self, index: VectorIndex, settings: Settings):
        self.index, self.settings = index, settings
        self.search_docs, self.run_sql, self.get_kpi_definition = make_tools(index, settings)

    def ask(self, question: str) -> AgentResult:
        q = question.lower()
        calls: list[dict] = []
        parts: list[str] = []

        kpi = next((k for k in ["cpa", "roas", "ctr", "pacing", "mer"] if re.search(rf"\b{k}\b", q)), None)
        if kpi and re.search(r"\b(defin\w*|mean\w*|calculat\w*|formula)\b", q):
            calls.append({"tool": "get_kpi_definition", "args": {"kpi": kpi}})
            parts.append(self.get_kpi_definition(kpi))
            return AgentResult(" ".join(parts), calls)

        channel = next((v for k, v in CHANNEL_WORDS.items() if re.search(rf"\b{k}\b", q)), None)
        month = next((m for m in MONTHS if m in q), None)
        wants_number = kpi in {"cpa", "roas"} or re.search(r"\b(spend|spent|conversions|revenue)\b", q)
        if wants_number:
            where = []
            if channel:
                where.append(f"channel = '{channel}'")
            if month:
                where.append(f"date between '{MONTHS[month][0]}' and '{MONTHS[month][1]}'")
            sql = ("select round(sum(spend), 0) as spend, round(sum(conversions), 0) as conversions, "
                   "round(sum(spend) / sum(conversions), 2) as cpa, round(sum(revenue) / sum(spend), 2) as roas "
                   f"from campaign_daily{' where ' + ' and '.join(where) if where else ''}")
            calls.append({"tool": "run_sql", "args": {"query": sql}})
            r = self.run_sql(sql)
            spend, conv, cpa, roas = r["rows"][0]
            scope = " ".join(filter(None, [channel, month.title() if month else None])) or "all channels, all dates"
            parts.append(f"From the database ({scope}): spend ${spend:,.0f}, {conv:,.0f} conversions, "
                         f"CPA ${cpa:,.2f}, ROAS {roas:.2f}x.")
            if channel == "Meta" and (month in (None, "october")):
                calls.append({"tool": "search_docs", "args": {"query": "Meta pixel double-fire incident"}})
                inc = self.search_docs("Meta pixel double-fire incident")[0]
                parts.append(f"Caution: {inc['text'].split('. ')[1]}. (source: {inc['source']})")
            return AgentResult(" ".join(parts), calls)

        calls.append({"tool": "search_docs", "args": {"query": question}})
        ans: Answer = rag_answer(question, self.index, self.settings)
        cites = ", ".join(f"[{i}] {s}" for i, s in enumerate((h.chunk.source for h in ans.hits), 1))
        return AgentResult(f"{ans.text}\n\nSources: {cites}", calls)


def make_agent(index: VectorIndex, settings: Settings):
    return GeminiAgent(index, settings) if settings.backend == "gemini" else OfflineAgent(index, settings)
