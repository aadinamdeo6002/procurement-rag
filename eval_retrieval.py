"""Score retrieval: for each question, where does the correct page show up in the results?"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

K = 10
PAGE_FORMAT = re.compile(r"^(\d+(-\d+)?|\*)$")  # 44, 3-12 or *


def load_questions(paths=("eval_questions.csv", "synthetic_questions.csv")):
    rows = []
    for p in paths:
        if not Path(p).exists():
            continue
        with open(p, encoding="utf-8-sig") as f:
            for line_no, r in enumerate(csv.DictReader(f), start=2):
                r = {k: (v or "").strip() for k, v in r.items() if k}
                if r.get("type") == "unanswerable":
                    continue
                src = r.get("source", "")
                if not src.endswith(".pdf") or " " in src or not PAGE_FORMAT.match(r.get("page", "")):
                    print(f"WARNING: skipped {p} line {line_no} (check commas): {r}")
                    continue
                rows.append(r)
    return rows


def parse_pages(value):
    """'44' -> (44, 44); '3-12' -> (3, 12); '*' -> None, meaning any page of the file."""
    if value == "*":
        return None
    lo, _, hi = value.partition("-")
    return int(lo), int(hi or lo)


def is_match(result, row):
    """A chunk matches if it is from the right file and covers an answer page.
    A chunk starts on result['page'] and can run onto the next page."""
    if result["source"] != row["source"]:
        return False
    pages = parse_pages(row["page"])
    if pages is None:
        return True
    lo, hi = pages
    return lo - 1 <= int(result["page"]) <= hi


def evaluate(search_fn, label, questions):
    per_type = defaultdict(list)
    misses = []
    for row in questions:
        results = search_fn(row["question"], K)
        rank = next((i + 1 for i, r in enumerate(results) if is_match(r, row)), None)
        per_type[row["type"]].append(rank)
        per_type["ALL"].append(rank)
        if rank is None or rank > 5:
            misses.append((row["id"], row["question"]))

    print(f"\n=== {label} ===")
    print(f"{'type':12} {'n':>4} {'hit@1':>7} {'hit@5':>7} {'MRR@10':>7}")
    summary = {}
    for t, ranks in sorted(per_type.items(), key=lambda kv: kv[0] != "ALL"):
        n = len(ranks)
        hit1 = sum(r == 1 for r in ranks if r) / n
        hit5 = sum(r <= 5 for r in ranks if r) / n
        mrr = sum(1 / r for r in ranks if r) / n
        summary[t] = (hit1, hit5, mrr)
        print(f"{t:12} {n:>4} {hit1:>7.2f} {hit5:>7.2f} {mrr:>7.2f}")
    print(f"\nMissed (not in top 5): {len(misses)}")
    for qid, q in misses:
        print(f"  [{qid}] {q}")
    return summary


if __name__ == "__main__":
    from search import VectorSearcher
    questions = load_questions()
    if not questions:
        sys.exit("No questions found. Create eval_questions.csv and/or run gen_questions.py first.")
    vs = VectorSearcher()
    evaluate(vs.search, "Vector search (bge-small, 300-word chunks)", questions)