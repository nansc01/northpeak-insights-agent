import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from run_eval import THRESHOLD, evaluate  # noqa: E402


def test_retrieval_quality_meets_threshold(index, settings):
    s = evaluate(index, settings)["summary"]
    assert s["hit@4"] >= THRESHOLD
    assert s["grounded"] >= THRESHOLD
