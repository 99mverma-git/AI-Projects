import json

from rag.bm25 import BM25, tokenize
from rag.citations import build_citations, build_context, cited_numbers, mark_used
from rag.filters import SearchFilters
from rag.fusion import reciprocal_rank_fusion
from rag.query_rewriter import rewrite_query


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The policies for remote days") == ["policy", "remote", "day"]
    assert tokenize("policy") == tokenize("policies")
    assert tokenize("employees leaves") == tokenize("employee leave")
    assert "x-200" in tokenize("Model X-200 spec")


def test_bm25_prefers_rare_exact_terms():
    docs = [
        "Remote work is allowed two days per week.",
        "The XJ-9 laptop is issued to engineers.",
        "Employees receive medical insurance and a bonus.",
    ]
    bm25 = BM25(docs)
    hits = bm25.search("Which laptop model XJ-9?", top_k=3)
    assert hits[0][0] == 1
    assert bm25.search("nothing matches here zzz") == []
    assert bm25.search("remote", allowed={1, 2}) == []


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"], ["b"]], k=60)
    assert fused[0][0] == "b"
    assert {item for item, _ in fused} == {"a", "b", "c"}


def test_filters_to_where_and_match():
    f = SearchFilters(document_ids=["d1", "d2"], source_types=["pdf"], page_from=2, page_to=4)
    assert f.to_where() == {"$and": [
        {"document_id": {"$in": ["d1", "d2"]}},
        {"source_type": "pdf"},
        {"page_number": {"$gte": 2}},
        {"page_number": {"$lte": 4}},
    ]}
    assert f.matches({"document_id": "d1", "page_number": 3})  # legacy = pdf
    assert not f.matches({"document_id": "d1", "page_number": 5, "source_type": "pdf"})
    assert not f.matches({"document_id": "d3", "page_number": 3, "source_type": "pdf"})
    assert SearchFilters().to_where() is None
    assert SearchFilters(section="bene").matches({"section": "HR > Benefits"})


def test_query_rewriting_with_fake_llm():
    def fake_generate(prompt, **kwargs):
        assert kwargs["format"] == "json"
        assert "user: How much leave do employees get?" in prompt
        return json.dumps({
            "standalone": "annual leave for contractors",
            "alternatives": ["contractor vacation days", "annual leave for contractors"],
        })

    history = [{"role": "user", "content": "How much leave do employees get?"},
               {"role": "assistant", "content": "20 days."}]
    out = rewrite_query("and contractors?", history, generate_fn=fake_generate)
    assert out["rewritten"]
    assert out["queries"] == [
        "annual leave for contractors", "and contractors?", "contractor vacation days"
    ]


def test_query_rewriting_falls_back_on_errors():
    out = rewrite_query("hello", generate_fn=lambda *a, **k: "not json")
    assert out == {"queries": ["hello"], "rewritten": False}

    def boom(*a, **k):
        raise ConnectionError
    assert rewrite_query("hi", generate_fn=boom)["queries"] == ["hi"]


def test_citations():
    results = [
        {"text": "Twenty days.", "metadata": {"document_id": "d", "filename": "a.pdf",
                                              "page_number": 1, "chunk_index": 0}},
        {"text": "Three days.", "metadata": {"document_id": "e", "filename": "b.docx",
                                             "page_number": 2, "chunk_index": 1,
                                             "unit": "section", "section": "Remote"}},
    ]
    context = build_context(results)
    assert "[1] a.pdf, page 1" in context
    assert "[2] b.docx, section 2, section: Remote" in context

    assert cited_numbers("Leave [1]. Remote [1, 2][2] and [9].", 2) == [1, 2]
    citations = mark_used(build_citations(results), "Only [2].")
    assert [c["cited"] for c in citations] == [False, True]
    assert citations[1]["filename"] == "b.docx"
