"""Evaluate retrieval and answers on a golden question set.

Metrics:
  hit@1 / hit@k  - the expected source document is in the top 1 / top k retrieved chunks
  MRR            - mean reciprocal rank of the first chunk from the expected source
  grounded       - the expected fact appears in the retrieved context (the answer CAN be grounded)
  answer_has_fact- the expected fact appears in the final answer text
Writes eval/results.md and exits non-zero if hit@k falls below the threshold (used in CI).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from insights_agent.config import Settings  # noqa: E402
from insights_agent.index import VectorIndex  # noqa: E402
from insights_agent.rag import answer  # noqa: E402

HERE = Path(__file__).resolve().parent
THRESHOLD = 0.85


def evaluate(index: VectorIndex, settings: Settings, k: int = 4) -> dict:
    rows = [json.loads(l) for l in (HERE / "golden.jsonl").read_text().splitlines() if l.strip()]
    results = []
    for r in rows:
        a = answer(r["question"], index, settings, k=k)
        sources = [h.chunk.source for h in a.hits]
        rank = next((i for i, s in enumerate(sources, 1) if s == r["source"]), None)
        context = " ".join(h.chunk.text for h in a.hits)
        results.append({
            "question": r["question"], "expected": r["source"], "rank": rank,
            "grounded": r["must_include"].lower() in context.lower(),
            "answer_has_fact": r["must_include"].lower() in a.text.lower(),
        })
    n = len(results)
    summary = {
        "questions": n,
        "hit@1": sum(1 for x in results if x["rank"] == 1) / n,
        f"hit@{k}": sum(1 for x in results if x["rank"]) / n,
        "mrr": sum(1 / x["rank"] for x in results if x["rank"]) / n,
        "grounded": sum(x["grounded"] for x in results) / n,
        "answer_has_fact": sum(x["answer_has_fact"] for x in results) / n,
        "mode": settings.backend,
    }
    return {"summary": summary, "results": results}


def write_report(out: dict, k: int = 4) -> str:
    s = out["summary"]
    lines = [f"# Evaluation results ({s['mode']} mode)", "",
             f"{s['questions']} golden questions.", "",
             "| Metric | Score |", "|---|---|"]
    for key in ["hit@1", f"hit@{k}", "mrr", "grounded", "answer_has_fact"]:
        lines.append(f"| {key} | {s[key]:.2f} |")
    lines += ["", "| Question | Expected source | Rank | Grounded | Answer has fact |", "|---|---|---|---|---|"]
    for r in out["results"]:
        lines.append(f"| {r['question']} | {r['expected']} | {r['rank'] or '-'} | "
                     f"{'yes' if r['grounded'] else 'no'} | {'yes' if r['answer_has_fact'] else 'no'} |")
    text = "\n".join(lines) + "\n"
    (HERE / "results.md").write_text(text)
    return text


if __name__ == "__main__":
    settings = Settings()
    idx = VectorIndex.build(settings)
    out = evaluate(idx, settings)
    print(write_report(out).split("\n\n| Question")[0])
    sys.exit(0 if out["summary"]["hit@4"] >= THRESHOLD else 1)
