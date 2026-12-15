import re

from rank_bm25 import BM25Okapi

from search import VectorSearcher

TOKEN = re.compile(r"[a-z0-9]+")
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text):
    return TOKEN.findall(text.lower())


class BM25Searcher:
    """Keyword search: scores chunks by how many rare query words they contain."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=5):
        scores = self.bm25.get_scores(tokenize(query))
        top = scores.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


class HybridSearcher:
    """Vector + BM25 merged with weighted Reciprocal Rank Fusion, optionally reranked."""

    def __init__(self, use_reranker=True, pool=20, rrf_k=60, bm25_weight=1.0):
        self.vector = VectorSearcher()
        self.bm25 = BM25Searcher(self.vector.chunks)
        self.pool, self.rrf_k, self.bm25_weight = pool, rrf_k, bm25_weight
        self.reranker = None
        if use_reranker:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(RERANK_MODEL)

    def search(self, query, k=5, rerank=None, bm25_weight=None):
        rerank = (self.reranker is not None) if rerank is None else rerank
        w_bm25 = self.bm25_weight if bm25_weight is None else bm25_weight
        fused = {}
        for weight, results in ((1.0, self.vector.search(query, self.pool)),
                                (w_bm25, self.bm25.search(query, self.pool))):
            for rank, r in enumerate(results, 1):
                entry = fused.setdefault(r["id"], {**r, "score": 0.0})
                entry["score"] += weight / (self.rrf_k + rank)
        candidates = sorted(fused.values(), key=lambda r: r["score"], reverse=True)
        if rerank:
            scores = self.reranker.predict([(query, c["text"]) for c in candidates])
            for c, s in zip(candidates, scores):
                c["score"] = float(s)
            candidates.sort(key=lambda r: r["score"], reverse=True)
        return candidates[:k]