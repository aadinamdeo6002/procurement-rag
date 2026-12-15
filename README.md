# Procurement Rules Assistant (RAG)

Ask questions about Indian public procurement rules and get answers with page-level citations.

**Live demo:** https://procurement-rag-svuvmiej4f2yrbvbtodsga.streamlit.app/

Covers 7 public documents (~1,800 chunks): General Financial Rules 2017, the Manuals for Procurement of Goods, Works and Non-Consultancy Services, and GeM's General Terms and Conditions, Incident Management Policy and custom bid guide.

## How it works

1. **Ingest:** extract text from PDFs, remove repeated headers and footers, split into 300-word chunks with 50-word overlap, keeping the source page of every chunk.
2. **Retrieve:** hybrid search. BM25 keyword search plus vector search (`bge-small-en-v1.5` embeddings in FAISS), merged with weighted Reciprocal Rank Fusion (BM25 weight 3).
3. **Generate:** the top 5 passages go to `gpt-oss-20b` (via Groq), prompted to answer only from them, cite every claim, and say so when the documents don't contain or explain the answer.

## Evaluation

41 questions: 13 hand-written (direct, paraphrased and exact-term questions) and 28 LLM-generated, reviewed by hand to remove junk ones. A result counts as correct if it comes from the right document and covers the right page or page range.

| Retrieval method | hit@1 | hit@5 | MRR@10 |
| --- | --- | --- | --- |
| Vector only | 0.37 | 0.73 | 0.50 |
| BM25 only | 0.59 | 0.93 | 0.72 |
| Hybrid (equal weights) | 0.46 | 0.88 | 0.63 |
| Hybrid, BM25 x2 | 0.51 | 0.93 | 0.67 |
| **Hybrid, BM25 x3 (used)** | **0.56** | **0.93** | **0.70** |
| Hybrid + cross-encoder reranker | 0.51 | 0.83 | 0.65 |

Compared with vector-only search, the final setup raises hit@5 from 0.73 to 0.93 and MRR from 0.50 to 0.70.

## Findings

- **Keyword search beats vector search on regulatory text.** Users ask using the documents' own terms ("quotation", "debarment", "Rule 154"), which favours BM25. Weighting BM25 3x in the hybrid kept BM25's hit@5 while also catching a paraphrased question that BM25 alone missed. BM25 alone still ranks slightly better at the top (MRR 0.72 vs 0.70), a difference of about one question on this set.
- **The reranker made retrieval worse.** `ms-marco-MiniLM` is trained on web search queries and doesn't transfer to Indian procurement rulebooks, so I left it out.
- **Synthetic questions are optimistic.** LLM-written questions reuse the chunk's wording, which inflates keyword-search scores (0.96 hit@5 on synthetic vs 0.85 on hand-written for the final setup), so the hand-written set is the more honest test.
- **Wrong answers had two separate causes.** Testing as a user, I found a confident but wrong answer about custom bids. The cause was a corpus gap (no document explained them) plus a prompt that let the LLM stretch a passing mention. I fixed both: a stricter prompt that separates "not found" from "mentioned but not explained", and a new source document, with a test question added to the evaluation set.

## Limitations

- The evaluation set is small (41 questions), so differences of a few points are within noise.
- Some answers appear in more than one document, but each question counts only one source as correct.
- Some scanned pages and merged words from PDF extraction are not handled (no OCR).
- Known miss: "What is the limit for purchase of goods without quotation?" is found by BM25 alone but not by the hybrid.
- Coverage is limited to 7 documents. Questions the system can't answer are logged to `unanswered_questions.csv` to find gaps.

## Run locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# put GROQ_API_KEY=... in a .env file
python chunk.py
python build_index.py
python compare.py       # evaluation
streamlit run app.py    # app
```

**Stack:** Python, pypdf, sentence-transformers, FAISS, rank_bm25, Groq, Streamlit