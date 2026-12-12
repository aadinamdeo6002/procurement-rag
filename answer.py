import os

from dotenv import load_dotenv
from groq import Groq

from search import VectorSearcher

load_dotenv()  # reads GROQ_API_KEY from the .env file
MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """You answer questions about Indian public procurement rules using ONLY the numbered context passages provided.
- Cite the passages you use, like [1] or [2][3].
- If the passages do not contain the answer, reply: "I couldn't find this in the documents." Do not guess.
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