"""
=========================================================
RERANKING (local cross-encoder)
=========================================================

Retrieval (vectors + BM25) is fast because the question and
each chunk are encoded SEPARATELY. A cross-encoder reads the
question and a chunk TOGETHER and outputs one relevance
score. That is much more accurate but too slow to run on
every chunk, so we only rerank the top ~20 candidates:

    retrieve 20 (cheap, high recall) -> rerank -> keep top 4

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (about 90 MB,
runs on a laptop CPU in well under a second for 20 pairs).
It needs `pip install -r requirements-rerank.txt`.

RERANKER=auto (default) uses it if it is installed and
otherwise skips reranking, so the app always works.
=========================================================
"""

import math

import config


class NoReranker:
    name = "none"

    def rerank(self, query, candidates):
        return candidates


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name):
        from sentence_transformers import CrossEncoder  # optional dependency

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates):
        if not candidates:
            return candidates

        scores = self.model.predict([(query, c["text"]) for c in candidates])

        for candidate, score in zip(candidates, scores):
            # Squash the raw logit into 0..1 so it is easy to read.
            candidate["scores"]["rerank"] = round(1 / (1 + math.exp(-float(score))), 4)

        return sorted(candidates, key=lambda c: c["scores"]["rerank"], reverse=True)


_reranker = None


def get_reranker():
    """Build the configured reranker once and reuse it."""

    global _reranker

    if _reranker is not None:
        return _reranker

    choice = config.RERANKER

    if choice in ("cross-encoder", "auto"):
        try:
            _reranker = CrossEncoderReranker(config.RERANK_MODEL)
            return _reranker
        except Exception as error:
            if choice == "cross-encoder":
                print("Cross-encoder reranker unavailable:", error)
            # auto: silently fall back to no reranking.

    _reranker = NoReranker()
    return _reranker


def set_reranker(reranker):
    """Swap the reranker (used by tests)."""

    global _reranker
    _reranker = reranker
