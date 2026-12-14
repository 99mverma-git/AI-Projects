"""
=========================================================
ADVANCED RAG PACKAGE
=========================================================

    loaders.py        PDF / DOCX / TXT / MD / CSV / HTML / URL -> pages
    chunker.py        structure-aware chunking (headings, paragraphs,
                      sentences) with overlap
    bm25.py           keyword search (BM25, written from scratch)
    filters.py        metadata filters (documents, type, pages)
    fusion.py         Reciprocal Rank Fusion of several result lists
    reranker.py       local cross-encoder reranking (optional)
    query_rewriter.py LLM query rewriting + multi-query expansion
    retriever.py      the full pipeline that ties it all together
    citations.py      numbered sources for grounded answers

Pipeline for one question:

    question --(rewrite)--> 1..3 queries
        each query --> vector search (ChromaDB)  --+
        each query --> keyword search (BM25)     --+--> RRF fusion
                                                        |
                                    cross-encoder rerank v
                                          top-k chunks with citations
=========================================================
"""
