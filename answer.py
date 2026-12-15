import os

from dotenv import load_dotenv
from groq import Groq

from search import VectorSearcher

load_dotenv()  # reads GROQ_API_KEY from the .env file
MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """You answer questions about Indian public procurement rules using ONLY the numbered context passages provided.
- Answer the exact question asked. If the passages only mention the topic in passing without answering the question (for example, the question asks what something is, but the passages only say where it is not allowed), reply: "The documents mention this but don't explain it." Then summarise in one sentence what they do say, with citations.
- If the passages say nothing relevant, reply: "I couldn't find this in the documents." Do not guess or use outside knowledge.
- Cite every sentence that states a fact, like [1] or [2][3].
- Keep answers under 150 words."""


def build_context(results):
    blocks = []
    for i, r in enumerate(results, 1):
        blocks.append(f"[{i}] (source: {r['source']}, page {r['page']})\n{r['text']}")
    return "\n\n".join(blocks)


def answer(question, searcher, client, k=5):
    results = searcher.search(question, k=k)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{build_context(results)}\n\nQuestion: {question}"},
    ]
    response = client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    return response.choices[0].message.content, results


if __name__ == "__main__":
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    searcher = VectorSearcher()
    while True:
        q = input("\nAsk a question (or press Enter to quit): ").strip()
        if not q:
            break
        text, results = answer(q, searcher, client)
        print("\n" + text)
        print("\nRetrieved passages:")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r['source']} page {r['page']}  (score {r['score']:.3f})")