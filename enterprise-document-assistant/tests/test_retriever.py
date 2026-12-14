import document_store
from indexing import delete_document, index_pages
from rag import reranker, retriever
from rag.filters import SearchFilters


HR = [
    "# Leave\nAll employees receive 20 days of annual leave per year.",
    "# Benefits\nEmployees receive medical insurance.\n\n# Equipment\nEngineers get the XJ-9 laptop.",
]
IT = ["# Security\nPasswords must be rotated every 90 days.\nVPN is required off site."]


def setup_library():
    index_pages("hr", "hr.pdf", HR)
    index_pages("it", "it.docx", IT, source_type="docx", unit="section")


def test_hybrid_search_returns_scores_and_metadata():
    setup_library()
    found = retriever.search("XJ-9 laptop", top_k=2)
    top = found["results"][0]
    assert "XJ-9" in top["text"]
    assert top["metadata"]["section"] == "Equipment"
    assert top["metadata"]["page_number"] == 2
    assert "bm25_rank" in top["scores"] and "vector_rank" in top["scores"]
    assert found["trace"]["vector_hits"] > 0 and found["trace"]["keyword_hits"] > 0


def test_modes():
    setup_library()
    keyword = retriever.search("passwords rotated", mode="keyword")
    assert keyword["trace"]["vector_hits"] == 0
    assert keyword["results"][0]["metadata"]["document_id"] == "it"
    vector = retriever.search("passwords rotated", mode="vector")
    assert vector["trace"]["keyword_hits"] == 0


def test_filters_across_documents():
    setup_library()
    only_hr = SearchFilters(document_ids=["hr"])
    ids = {r["metadata"]["document_id"] for r in retriever.search("days", only_hr, top_k=10)["results"]}
    assert ids == {"hr"}

    both = retriever.search("days", SearchFilters(document_ids=["hr", "it"]), top_k=10)["results"]
    assert {r["metadata"]["document_id"] for r in both} == {"hr", "it"}

    docx_only = retriever.search("days", SearchFilters(source_types=["docx"]), top_k=10)["results"]
    assert {r["metadata"]["filename"] for r in docx_only} == {"it.docx"}

    page_two = retriever.search("employees", SearchFilters(document_ids=["hr"], page_from=2), top_k=10)
    assert {r["metadata"]["page_number"] for r in page_two["results"]} == {2}

    section = retriever.search("employees", SearchFilters(section="benefit"), top_k=10)
    assert [r["metadata"]["section"] for r in section["results"]] == ["Benefits"]

    assert retriever.search("x", SearchFilters(document_ids=["nope"]))["results"] == []


def test_reranker_reorders():
    setup_library()

    class Reverse:
        name = "fake"

        def rerank(self, query, candidates):
            for i, c in enumerate(candidates):
                c["scores"]["rerank"] = i
            return list(reversed(candidates))

    reranker.set_reranker(Reverse())
    normal = retriever.search("laptop", top_k=10, rerank=False)["results"]
    reranked = retriever.search("laptop", top_k=10)
    assert reranked["trace"]["reranker"] == "fake"
    assert [r["id"] for r in reranked["results"]] == [r["id"] for r in reversed(normal)]


def test_query_rewriting_is_used(monkeypatch):
    setup_library()
    from rag import retriever as module
    monkeypatch.setattr(module, "rewrite_query", lambda q, h: {
        "queries": ["VPN off site", q], "rewritten": True
    })
    found = retriever.search("how do I connect from home?", rewrite=True)
    assert found["queries"] == ["VPN off site", "how do I connect from home?"]
    assert "VPN" in found["results"][0]["text"]


def test_index_cache_follows_edits_and_deletes():
    setup_library()
    assert retriever.search("XJ-9", mode="keyword")["results"]

    edited = [HR[0], HR[1].replace("XJ-9", "ZQ-7")]
    index_pages("hr", "hr.pdf", edited, page_numbers=[2], version=1)
    assert not retriever.search("XJ-9", mode="keyword")["results"]
    assert retriever.search("ZQ-7", mode="keyword")["results"]

    delete_document("hr")
    left = retriever.search("employees days", top_k=10)["results"]
    assert {r["metadata"]["document_id"] for r in left} <= {"it"}
    assert document_store.list_documents() == []
