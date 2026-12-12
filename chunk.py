import json
import re
from collections import Counter

from ingest import load_pdfs

CHUNK_SIZE = 300   # words per chunk
OVERLAP = 50       # words shared between neighbouring chunks
PAGE_NUM = re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE)


def group_by_file(pages):
    by_file = {}
    for p in pages:
        by_file.setdefault(p["source"], []).append(p)
    return by_file


def remove_repeated_lines(pages, threshold=0.3):
    """Remove headers/footers: lines that appear on 30%+ of a file's pages."""
    cleaned = []
    for source, file_pages in group_by_file(pages).items():
        counts = Counter()
        for p in file_pages:
            counts.update({line.strip() for line in p["text"].splitlines() if line.strip()})
        limit = max(3, threshold * len(file_pages))
        repeated = {line for line, c in counts.items() if c >= limit}
        for p in file_pages:
            lines = [l.strip() for l in p["text"].splitlines()
                     if l.strip() and l.strip() not in repeated and not PAGE_NUM.match(l)]
            cleaned.append({**p, "text": " ".join(lines)})
    return cleaned


def chunk_pages(pages, size=CHUNK_SIZE, overlap=OVERLAP):
    """Split each file into overlapping word windows, remembering the start page."""
    chunks = []
    for source, file_pages in group_by_file(pages).items():
        words, word_pages = [], []
        for p in file_pages:
            w = p["text"].split()
            words.extend(w)
            word_pages.extend([p["page"]] * len(w))
        for start in range(0, len(words), size - overlap):
            piece = words[start:start + size]
            if len(piece) >= 30:  # skip tiny leftovers
                chunks.append({"id": f"{source}#{len(chunks)}", "source": source,
                               "page": word_pages[start], "text": " ".join(piece)})
            if start + size >= len(words):
                break
    return chunks


if __name__ == "__main__":
    pages = remove_repeated_lines(load_pdfs())
    chunks = chunk_pages(pages)

    with open("chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    for source, n in Counter(c["source"] for c in chunks).items():
        print(f"{source:28} {n:5} chunks")
    print(f"\nTotal: {len(chunks)} chunks saved to chunks.jsonl")

    sample = chunks[len(chunks) // 2]
    print(f"\n--- Sample chunk: {sample['id']} (page {sample['page']}) ---\n")
    print(sample["text"][:700])