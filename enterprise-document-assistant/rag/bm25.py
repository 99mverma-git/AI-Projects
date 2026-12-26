"""
=========================================================
BM25 KEYWORD SEARCH (written from scratch)
=========================================================

Vector search is great at meaning ("time off" ~ "annual
leave") but weak at exact terms: product codes, names,
numbers, acronyms. BM25 is the classic keyword ranking
function used by Elasticsearch and Lucene:

    score(q, d) = sum over query terms t of
        IDF(t) * tf(t,d) * (k1 + 1)
                 / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

    tf    how often t appears in chunk d
    IDF   rare terms count more than common ones
    k1    term-frequency saturation (1.5)
    b     length normalisation (0.75)

Combining BM25 with vector search ("hybrid search") beats
either one alone on most benchmarks.
=========================================================
"""

import math
import re
from collections import Counter


STOPWORDS = set("""
a an and are as at be but by can did do does for from had has have how i if in
into is it its me my of on or our should so than that the their them then there
these they this to was we were what when where which who whom why will with you
your about please tell give show
""".split())


def _stem(word):
    # A tiny suffix stripper: "policies" -> "policy", "days" -> "day".
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text):
    words = re.findall(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*", (text or "").lower())
    return [_stem(w) for w in words if w not in STOPWORDS]


class BM25:

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.count = len(documents)
        self.avgdl = (sum(self.doc_lengths) / self.count) if self.count else 0.0

        df = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        # BM25+ style IDF that never goes negative.
        self.idf = {
            term: math.log(1 + (self.count - n + 0.5) / (n + 0.5))
            for term, n in df.items()
        }

    def score(self, query_tokens, index):
        freqs = self.doc_freqs[index]
        length = self.doc_lengths[index]
        norm = self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1))
        total = 0.0
        for term in query_tokens:
            tf = freqs.get(term)
            if tf:
                total += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return total

    def search(self, query, top_k=10, allowed=None):
        """
        Return [(index, score)] best first. `allowed` is an
        optional set of indexes (used for metadata filters).
        """

        query_tokens = tokenize(query)
        if not query_tokens or not self.count:
            return []

        candidates = allowed if allowed is not None else range(self.count)
        scored = [(i, self.score(query_tokens, i)) for i in candidates]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
