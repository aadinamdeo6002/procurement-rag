from eval_retrieval import evaluate, load_questions
from hybrid import HybridSearcher

questions = load_questions()
hs = HybridSearcher(use_reranker=True)

methods = [
    ("Vector only", hs.vector.search),
    ("BM25 only", hs.bm25.search),
    ("Hybrid (RRF)", lambda q, k: hs.search(q, k, rerank=False)),
    ("Hybrid, BM25 x2", lambda q, k: hs.search(q, k, rerank=False, bm25_weight=2.0)),
    ("Hybrid, BM25 x3", lambda q, k: hs.search(q, k, rerank=False, bm25_weight=3.0)),
    ("Hybrid + reranker", lambda q, k: hs.search(q, k, rerank=True)),
]
results = {name: evaluate(fn, name, questions) for name, fn in methods}

print("\n\n=== SUMMARY (all questions) ===")
print(f"{'method':20} {'hit@1':>7} {'hit@5':>7} {'MRR@10':>7}")
for name, summary in results.items():
    h1, h5, mrr = summary["ALL"]
    print(f"{name:20} {h1:>7.2f} {h5:>7.2f} {mrr:>7.2f}")