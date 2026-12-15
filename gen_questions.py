"""Create a synthetic evaluation set: an LLM writes one question per sampled chunk."""
import csv
import os
import random
import time

from dotenv import load_dotenv
from groq import Groq

from build_index import load_chunks

load_dotenv()
MODEL = "openai/gpt-oss-20b"
PER_DOC = 5          # questions to keep per document
CANDIDATES = 9       # chunks to try per document (some get skipped)

PROMPT = """Below is a passage from an Indian government procurement document.
Write ONE question that a buyer, seller or procurement officer might ask, which this passage answers with a specific fact (a limit, time period, rule, condition, who approves what, etc.).
Rules:
- Phrase it the way a real user would ask, in your own words. Do not copy long phrases from the passage.
- The question must make sense on its own, without seeing the passage.
- If the passage has no clear fact (e.g. table of contents, blank form, index), reply with exactly: SKIP
Reply with only the question or SKIP.

Passage:
{text}"""


def main():
    random.seed(42)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    chunks = load_chunks()

    by_source = {}
    for c in chunks:
        by_source.setdefault(c["source"], []).append(c)

    rows = []
    for source, doc_chunks in by_source.items():
        kept = 0
        for c in random.sample(doc_chunks, min(CANDIDATES, len(doc_chunks))):
            if kept == PER_DOC:
                break
            resp = client.chat.completions.create(
                model=MODEL, temperature=0,
                messages=[{"role": "user", "content": PROMPT.format(text=c["text"])}])
            q = (resp.choices[0].message.content or "").strip().strip('"')
            time.sleep(2)  # stay well inside the free-tier rate limit
            if not q or q.upper().startswith("SKIP"):
                continue
            kept += 1
            rows.append({"id": f"s{len(rows) + 1}", "question": q, "source": source,
                         "page": c["page"], "type": "synthetic"})
            print(f"{source:28} p.{c['page']:<4} {q}")

    with open("synthetic_questions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question", "source", "page", "type"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} questions to synthetic_questions.csv")


if __name__ == "__main__":
    main()