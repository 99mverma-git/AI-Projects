"""
=========================================================
HYBRID RETRIEVER (the full advanced-RAG pipeline)
=========================================================

    question
       |  1. query rewriting (optional, LLM)
       v
    1-3 queries
       |  2. for each query:
       |       vector search  (ChromaDB, meaning)
       |       keyword search (BM25, exact terms)
       |     both restricted by metadata filters
       v
    3. Reciprocal Rank Fusion of all ranked lists
       |
       v
    4. cross-encoder reranking of the top candidates
       |
       v
    top-k chunks, each with every score that produced it

Every step is recorded in `trace`, so the API and the UI
can show WHY a passage was retrieved (great for debugging
and for explaining RAG in an interview).
=========================================================
"""

import time

import config
import ollama_client
from vector_store import get_collection

from .bm25 import BM25
from .filters import SearchFilters
from .fusion import reciprocal_rank_fusion
from .query_rewriter import rewrite_query
from .reranker import get_reranker


# ---------------------------------------------------------
# Keyword index cache
# ---------------------------------------------------------
# BM25 needs every chunk's text. We build it from ChromaDB
# (the single source of truth) and rebuild after indexing.

_cache = {"generation": 0, "built": -1, "collection": None,
          "ids": [], "texts": [], "metadatas": [], "bm25": None}


def invalidate():
    """Call after chunks are added or removed."""

    _cache["generation"] += 1


def _keyword_index():
    collection = get_collection()
    stale = (
        _cache["built"] != _cache["generation"]
        or _cache["collection"] is not collection
    )

    if stale:
        data = collection.get(include=["documents", "metadatas"])
        _cache["ids"] = data["ids"]
        _cache["texts"] = data["documents"] or []
        _cache["metadatas"] = data["metadatas"] or []
        # Index the section heading too, so "remote work policy" matches
        # a chunk under the heading "Remote work".
        _cache["bm25"] = BM25([
            f"{m.get('section', '')} {t}"
            for t, m in zip(_cache["texts"], _cache["metadatas"])
        ])
        _cache["built"] = _cache["generation"]
        _cache["collection"] = collection

    return _cache


# ---------------------------------------------------------
# Retrieval
# ---------------------------------------------------------

def _vector_search(collection, embedding, where, n_results):
    kwargs = {
        "query_embeddings": [embedding],
        "n_results": n_results,
        "include": ["distances"],
    }
    if where:
        kwargs["where"] = where
    result = collection.query(**kwargs)
    return list(zip(result["ids"][0], result["distances"][0])) if result["ids"] else []


def search(
    question,
    filters=None,
    top_k=4,
    rewrite=False,
    history=None,
    rerank=True,
    candidates=None,
    mode="hybrid",
):
    """
    Run the pipeline. `mode` is "hybrid", "vector" or "keyword"
    (the last two are handy for comparing in the /search API).

    Returns {"results": [...], "queries": [...], "trace": {...}}.
    Each result: {"id", "text", "metadata", "scores"}.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    filters = filters or SearchFilters()
    candidates = candidates or max(config.RETRIEVAL_CANDIDATES, top_k)
    started = time.perf_counter()
    trace = {"filters": filters.describe(), "mode": mode}

    # 1. Query rewriting
    queries = [question]
    if rewrite:
        rewritten = rewrite_query(question, history)
        queries = rewritten["queries"]
        trace["rewritten"] = rewritten["rewritten"]
    trace["queries"] = queries

    index = _keyword_index()
    allowed = {
        i for i, meta in enumerate(index["metadatas"]) if filters.matches(meta)
    }
    trace["searchable_chunks"] = len(allowed)

    if not allowed:
        trace["ms"] = round((time.perf_counter() - started) * 1000)
        return {"results": [], "queries": queries, "trace": trace}

    position = {chunk_id: i for i, chunk_id in enumerate(index["ids"])}
    ranked_lists = []
    vector_hits, keyword_hits = {}, {}

    # 2a. Vector search (one embedding call for all queries)
    if mode in ("hybrid", "vector"):
        collection = get_collection()
        where = filters.to_where()
        # Section filters are applied after the query, so ask for extra.
        n_results = min(candidates * (3 if filters.section else 1), len(allowed))
        for embedding in ollama_client.generate_embeddings(queries):
            hits = [
                (chunk_id, distance)
                for chunk_id, distance in _vector_search(collection, embedding, where, n_results)
                if chunk_id in position and position[chunk_id] in allowed
            ][:candidates]
            ranked_lists.append([chunk_id for chunk_id, _ in hits])
            for rank, (chunk_id, distance) in enumerate(hits, start=1):
                best = vector_hits.get(chunk_id)
                if best is None or rank < best[0]:
                    vector_hits[chunk_id] = (rank, distance)

    # 2b. Keyword search (BM25)
    if mode in ("hybrid", "keyword"):
        for query in queries:
            hits = index["bm25"].search(query, top_k=candidates, allowed=allowed)
            ranked_lists.append([index["ids"][i] for i, _ in hits])
            for rank, (i, score) in enumerate(hits, start=1):
                chunk_id = index["ids"][i]
                best = keyword_hits.get(chunk_id)
                if best is None or rank < best[0]:
                    keyword_hits[chunk_id] = (rank, score)

    # 3. Fusion
    fused = reciprocal_rank_fusion(ranked_lists, k=config.RRF_K)[:candidates]
    trace["vector_hits"] = len(vector_hits)
    trace["keyword_hits"] = len(keyword_hits)
    trace["fused_candidates"] = len(fused)

    results = []
    for chunk_id, rrf in fused:
        i = position[chunk_id]
        scores = {"rrf": round(rrf, 5)}
        if chunk_id in vector_hits:
            scores["vector_rank"] = vector_hits[chunk_id][0]
            scores["vector_distance"] = round(vector_hits[chunk_id][1], 4)
        if chunk_id in keyword_hits:
            scores["bm25_rank"] = keyword_hits[chunk_id][0]
            scores["bm25"] = round(keyword_hits[chunk_id][1], 3)
        results.append({
            "id": chunk_id,
            "text": index["texts"][i],
            "metadata": index["metadatas"][i],
            "scores": scores,
        })

    # 4. Reranking
    reranker = get_reranker() if rerank else None
    if reranker is not None and reranker.name != "none":
        rerank_started = time.perf_counter()
        results = reranker.rerank(queries[0], results)
        trace["rerank_ms"] = round((time.perf_counter() - rerank_started) * 1000)
    trace["reranker"] = reranker.name if reranker else "off"

    trace["ms"] = round((time.perf_counter() - started) * 1000)
    return {"results": results[:top_k], "queries": queries, "trace": trace}
