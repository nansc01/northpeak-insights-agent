"""Command line:
    python -m insights_agent index                 build the vector index
    python -m insights_agent ask "question"        RAG answer with citations
    python -m insights_agent agent "question"      agent with tools (search, SQL, KPI lookup)
"""
from __future__ import annotations

import json
import sys

from .agent import make_agent
from .config import Settings
from .index import VectorIndex, get_index
from .rag import answer


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in {"index", "ask", "agent"}:
        print(__doc__)
        return 1
    settings = Settings()
    cmd = argv[0]
    if cmd == "index":
        idx = VectorIndex.build(settings)
        idx.save(settings.index_dir)
        print(f"Indexed {len(idx.chunks)} chunks with {idx.embedder.name} embeddings -> {settings.index_dir}")
        return 0
    question = " ".join(argv[1:])
    idx = get_index(settings)
    if cmd == "ask":
        a = answer(question, idx, settings)
        print(a.text)
        print("\nSources:", ", ".join(f"[{i}] {h.chunk.source}" for i, h in enumerate(a.hits, 1)))
    else:
        r = make_agent(idx, settings).ask(question)
        print(r.text)
        print("\nTool calls:", json.dumps(r.tool_calls, indent=2))
    print(f"(mode: {getattr(r, 'mode', settings.backend) if cmd == 'agent' else settings.backend})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
