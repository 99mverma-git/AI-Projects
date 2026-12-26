"""
=========================================================
RECIPROCAL RANK FUSION (RRF)
=========================================================

Vector scores (cosine distance) and BM25 scores are on
completely different scales, so we cannot just add them.
RRF only uses each result's RANK in each list:

    rrf(d) = sum over lists L of  1 / (k + rank_L(d))

A chunk ranked high by several lists (or several rewritten
queries) wins. k = 60 is the value from the original paper
(Cormack et al., 2009) and works well almost everywhere.
=========================================================
"""


def reciprocal_rank_fusion(ranked_lists, k=60):
    """
    ranked_lists: list of lists of ids, best first.
    Returns [(id, score)] best first.
    """

    scores = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
