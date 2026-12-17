"""Check the Gemini code paths with a fake client: no network, no key.
They confirm we call the google-genai SDK the way it expects (task types, tools, system prompt)."""
from types import SimpleNamespace

import numpy as np

from insights_agent import agent as agent_mod
from insights_agent import rag as rag_mod
from insights_agent.embeddings import GeminiEmbedder


class FakeModels:
    def __init__(self):
        self.calls = []

    def embed_content(self, model, contents, config):
        self.calls.append(("embed", model, config.task_type, len(contents)))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, float(i), 0.5]) for i, _ in enumerate(contents)])

    def generate_content(self, model, contents, config):
        if model in getattr(self, "overloaded", ()):
            from google.genai import errors
            raise errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
        self.calls.append(("generate", model, config))
        history = [
            SimpleNamespace(parts=[SimpleNamespace(function_call=SimpleNamespace(name="run_sql", args={"query": "select 1"}),
                                                   function_response=None)]),
            SimpleNamespace(parts=[SimpleNamespace(function_call=None,
                                                   function_response=SimpleNamespace(response={"result": {"rows": [[1]]}}))]),
        ]
        return SimpleNamespace(text="ok [1]", automatic_function_calling_history=history, candidates=[])


def test_gemini_embedder_uses_document_and_query_task_types():
    fake = SimpleNamespace(models=FakeModels())
    e = GeminiEmbedder(fake, "gemini-embedding-001", batch_size=2)
    docs = e.embed_documents(["a", "b", "c"])
    q = e.embed_query("hello")
    assert docs.shape == (3, 3) and np.allclose(np.linalg.norm(docs, axis=1), 1)
    kinds = [c[2] for c in fake.models.calls]
    assert kinds == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
    assert q.shape == (3,)


def test_gemini_rag_sends_system_prompt_and_context(index, settings, monkeypatch):
    fake = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr(rag_mod, "gemini_client", lambda s: fake)
    from dataclasses import replace
    a = rag_mod.answer("CPA target?", index, replace(settings, backend="gemini"))
    _, model, config = fake.models.calls[0]
    assert a.mode == "gemini" and a.text == "ok [1]"
    assert "Answer ONLY from the numbered context" in config.system_instruction


def test_gemini_agent_passes_tools_and_records_calls(index, settings, monkeypatch):
    fake = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr(agent_mod, "gemini_client", lambda s: fake)
    r = agent_mod.GeminiAgent(index, settings).ask("Meta CPA in October?")
    _, _, config = fake.models.calls[0]
    assert [t.__name__ for t in config.tools] == ["search_docs", "run_sql", "get_kpi_definition"]
    assert config.automatic_function_calling.maximum_remote_calls == 6
    assert r.tool_calls[0]["tool"] == "run_sql" and r.tool_calls[0]["args"] == {"query": "select 1"}
    assert "rows" in r.tool_calls[0]["result"]


def test_falls_back_when_model_is_overloaded(index, settings, monkeypatch):
    from dataclasses import replace
    fake = SimpleNamespace(models=FakeModels())
    fake.models.overloaded = {"busy-model"}
    monkeypatch.setattr(agent_mod, "gemini_client", lambda s: fake)
    s = replace(settings, gemini_model="busy-model", fallback_models=("backup-model",))
    r = agent_mod.GeminiAgent(index, s).ask("Meta CPA?")
    assert r.mode == "gemini (backup-model)"
    assert [c[1] for c in fake.models.calls] == ["backup-model"]


def test_parallel_tool_results_match_their_calls(index, settings, monkeypatch):
    fake = SimpleNamespace(models=FakeModels())
    def generate_content(model, contents, config):
        call = lambda n: SimpleNamespace(function_call=SimpleNamespace(name=n, args={}), function_response=None)
        resp = lambda n, v: SimpleNamespace(function_call=None, function_response=SimpleNamespace(name=n, response={"result": v}))
        history = [SimpleNamespace(parts=[call("search_docs"), call("run_sql")]),
                   SimpleNamespace(parts=[resp("search_docs", "docs"), resp("run_sql", "rows")])]
        return SimpleNamespace(text="ok", automatic_function_calling_history=history, candidates=[])
    fake.models.generate_content = generate_content
    monkeypatch.setattr(agent_mod, "gemini_client", lambda s: fake)
    r = agent_mod.GeminiAgent(index, settings).ask("q")
    assert "docs" in r.tool_calls[0]["result"] and "rows" in r.tool_calls[1]["result"]
