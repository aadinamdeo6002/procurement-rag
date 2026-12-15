import os

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from answer import answer
from hybrid import HybridSearcher

load_dotenv()
BM25_WEIGHT = 3.0  # winning setup from compare.py

st.set_page_config(page_title="Procurement Rules Assistant")


@st.cache_resource(show_spinner="Loading search models (first run takes a minute)...")
def load_system():
    searcher = HybridSearcher(use_reranker=False, bm25_weight=BM25_WEIGHT)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return searcher, client


st.title("Procurement Rules Assistant")
st.caption("Ask about India's General Financial Rules 2017, the procurement manuals for goods, "
           "works and services, and GeM's terms, incident policy and custom bids. "
           "Every answer cites its source pages.")

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Your question is searched with **hybrid retrieval**: BM25 keyword search plus "
        "vector search (bge-small embeddings, FAISS), merged with weighted Reciprocal Rank Fusion.\n"
        "2. The top 5 passages go to an LLM (gpt-oss-20b via Groq), which must answer only from them "
        "and cite them.\n"
        "3. If the passages don't contain the answer, it says so instead of guessing.")
    st.header("Try")
    st.markdown("- Should a late bid be considered?\n"
                "- When can a seller be suspended on GeM?\n"
                "- What is a custom bid on GeM?")

searcher, client = load_system()
question = st.text_input("Your question", placeholder="e.g. When can a seller be suspended on GeM?")

if question:
    with st.spinner("Searching the documents..."):
        text, results = answer(question, searcher, client)
    st.markdown(text)

    # log questions the documents can't answer, to find gaps in the corpus
    if text.startswith(("I couldn't find", "The documents mention")):
        with open("unanswered_questions.csv", "a", encoding="utf-8") as f:
            f.write(question.replace(",", " ") + "\n")

    st.subheader("Sources")
    for i, r in enumerate(results, 1):
        with st.expander(f"[{i}] {r['source']}, page {r['page']}"):
            st.write(r["text"])