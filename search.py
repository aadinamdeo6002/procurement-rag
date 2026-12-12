import faiss
from sentence_transformers import SentenceTransformer

from build_index import MODEL_NAME, load_chunks

# bge models work better when search queries carry this instruction
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class VectorSearcher:
    def __init__(self):
        self.chunks = load_chunks()
        self.index = faiss.read_index("index.faiss")
        self.model = SentenceTransformer(MODEL_NAME)

    def search(self, query, k=5):
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        scores, ids = self.index.search(q.astype("float32"), k)
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]


if __name__ == "__main__":
    searcher = VectorSearcher()
    while True:
        query = input("\nAsk a question (or press Enter to quit): ").strip()
        if not query:
            break
        for r in searcher.search(query):
            print(f"\n[{r['score']:.3f}] {r['source']} page {r['page']}")
            print(r["text"][:300] + " ...")