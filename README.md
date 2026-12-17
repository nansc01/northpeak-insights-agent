# Northpeak Insights Agent: RAG + tool-using agent on Gemini / Vertex AI

A marketing analytics assistant for **Northpeak Outdoor**, a made-up outdoor-gear brand. It answers questions two ways:

- **RAG (retrieval-augmented generation):** searches a knowledge base of KPI definitions, the measurement plan, the QA incident log, creative tests, channel playbooks and weekly reports, then answers **only from what it found, with citations**.
- **Agent:** Gemini decides which **tools** to call (search the docs, run a read-only SQL query on campaign data, look up a KPI definition), calls them, and answers from the results.

*All data, documents and numbers are invented.*

**Repo:** https://github.com/nansc01/northpeak-insights-agent

```
                         ┌──────────────── RAG ────────────────┐
question ──▶ embed ──▶  vector search over 66 chunks ──▶ top-k passages ──▶ Gemini: "answer only from [1]..[k], cite"
                         └─────────────────────────────────────┘
question ──▶ Gemini agent ──▶ chooses tools ──▶ search_docs | run_sql (read-only DuckDB) | get_kpi_definition ──▶ answer
```

## Run it

```bash
pip install -r requirements.txt
python scripts/build_data.py                       # documents + DuckDB campaign table
python -m insights_agent index                     # chunk + embed + save the vector index
python -m insights_agent ask "Why were Meta conversions inflated in October?"
python -m insights_agent agent "What was Meta CPA in October?"
pytest -q                                          # 26 tests
python eval/run_eval.py                            # retrieval evaluation -> eval/results.md
```

### Two backends

| | `offline` (default) | `gemini` |
|---|---|---|
| Embeddings | TF-IDF (scikit-learn) | Gemini embeddings (`gemini-embedding-001`), document vs. query task types |
| Answers | Extractive: quotes the best sentences with citations, never invents text | Gemini (default `gemini-3.5-flash-lite`, with automatic fallback to other Flash models) with a grounding system prompt |
| Agent | Rule-based router over the same tools | Gemini automatic function calling over the same tools |
| Needs | Nothing | A Gemini API key **or** Vertex AI (project + `gcloud` login); see `.env.example` |

The offline backend lets the whole pipeline, its guardrails and its tests run in CI with no key. The Gemini code paths are also checked with a fake client (`tests/test_gemini_wiring.py`) for task types, the system prompt, tool wiring, fallback and the trace.

### Live run on Gemini (December 2026, `gemini-3.5-flash-lite`, Gemini embeddings)

```text
$ python -m insights_agent agent "What was Meta CPA in October?"

According to DuckDB (`campaign_daily`), Meta's October 2026 spend was $45,964.09, conversions were 1,452.9,
and the raw CPA was $31.64. However, per `qa_incident_log.md` (INC-2026-014), a pixel double-fire inflated
Meta conversions by about 38% from October 14-16. Guidance recommends excluding these dates from CPA trend analysis.

Tool calls: search_docs("October Meta CPA incident pixel double fire")
            run_sql("SELECT sum(spend), sum(conversions), sum(spend)/sum(conversions) ... channel = 'Meta' AND October")
            -> rows: [[45964.09, 1452.9, 31.636]]
```

Every number in the answer matches the SQL result in the trace.

### What testing it live caught

The first live runs gave a confident but wrong CPA ($39.81). The trace showed why: every tool call was failing on Python 3.9 (type hints written as strings broke the SDK's argument check), and the model filled the gap with a guess. Fixes: real type hints plus a test that checks them; each tool's result or error now shows in the trace; the agent must report only numbers a query returned and must say so when a tool fails; and automatic fallback when a model is retired, busy or slow (404/429/5xx).

## What it demonstrates

| Concept | Where |
|---|---|
| Chunking with context (title and section heading kept on every chunk) | `insights_agent/chunking.py` |
| Embeddings and a vector index with cosine search and metadata filters | `embeddings.py`, `index.py` |
| Grounded generation with numbered citations and "I don't know" behavior | `rag.py` |
| Tool use / function calling with typed Python tools | `tools.py`, `agent.py` |
| Guardrails: read-only SQL (one SELECT, no write keywords, DuckDB read-only, 50-row cap) | `tools.py`, `tests/test_tools_agent.py` |
| Domain guardrail: the agent warns before using Meta CPA from a known bad-data window | `agent.py` |
| Evaluation: golden questions with hit@k, MRR and groundedness; CI fails below 85% | `eval/` |

## Evaluation (offline mode)

20 golden questions, each with the document that should answer it and a fact the answer must contain.

| Metric | Score |
|---|---|
| hit@1 (right document ranked first) | 0.85 |
| hit@4 (right document in the top 4) | 1.00 |
| MRR | 0.91 |
| Grounded (the fact is in the retrieved context) | 1.00 |
| Answer contains the fact (extractive answer) | 0.85 |

Retrieval finds the right source for every question. The three misses are the extractive answer picking a neighboring sentence; a Gemini answer reads all retrieved passages, which is where the LLM adds value. Full table: `eval/results.md`.

## Planted facts the agent should catch

- **Meta pixel double-fire, Oct 14-16, 2026:** Meta conversions inflated about 38%. The agent flags this whenever it reports Meta CPA for October.
- **TikTok API outage, Sep 22-23:** TikTok data missing for that week.
- **Creative test CT-07:** the orange CTA button lifted conversion rate 18%.

## How this maps to Google Cloud at scale

| This repo | Production on Google Cloud |
|---|---|
| In-memory vector index (66 chunks) | Vertex AI Vector Search, BigQuery vector search, or Vertex AI RAG Engine |
| DuckDB `campaign_daily` | BigQuery |
| Python tools + automatic function calling | Same tools, or an agent built with Google's agent tooling on Vertex AI |
| Golden-set evaluation in CI | The same set, run on every change to prompts, chunking or models |

Built by Nancy (Songchen) Nan.
