from insights_agent.chunking import load_corpus
from insights_agent.index import VectorIndex
from insights_agent.rag import answer, build_context


def test_chunks_keep_title_and_heading(settings):
    chunks = load_corpus(settings.docs_dir)
    ct07 = [c for c in chunks if "CT-07" in c.heading]
    assert ct07 and ct07[0].title == "Creative test results"
    assert "Creative test results > Test CT-07" in ct07[0].embed_text


def test_no_chunk_is_empty_or_huge(settings):
    for c in load_corpus(settings.docs_dir):
        assert c.text.strip()
        assert len(c.text) < 2000


def test_retrieval_finds_planted_incident(index):
    hits = index.search("why were Meta conversions inflated in October", k=3)
    assert "qa_incident_log.md" in [h.chunk.source for h in hits]


def test_source_filter(index):
    hits = index.search("definition", k=3, source_prefix="kpi_definitions")
    assert hits and all(h.chunk.source == "kpi_definitions.md" for h in hits)


def test_answer_cites_passages(index, settings):
    a = answer("Which CTA button color won the test?", index, settings)
    assert "orange" in a.text.lower()
    assert "[1]" in a.text
    assert a.sources[0] == "creative_test_results.md"


def test_unknown_question_says_so(index, settings):
    a = answer("zzqx flurbo", index, settings)
    assert "don't have that" in a.text


def test_context_is_numbered(index):
    ctx = build_context(index.search("pacing", k=2))
    assert ctx.startswith("[1] (") and "\n\n[2] (" in ctx


def test_index_round_trip(index, settings):
    index.save(settings.index_dir)
    loaded = VectorIndex.load(settings)
    assert len(loaded.chunks) == len(index.chunks)
    assert loaded.search("CPA target", k=1)[0].chunk.source == index.search("CPA target", k=1)[0].chunk.source
