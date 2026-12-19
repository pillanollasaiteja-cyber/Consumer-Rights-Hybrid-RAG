import os
import re
import json
import pickle
import streamlit as st
import numpy as np
import torch

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from google import genai

# Load API key
# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load API key from gemini.env
ENV_PATH = os.path.join(BASE_DIR, "gemini.env")

load_dotenv(dotenv_path=ENV_PATH, override=True)

api_key = os.getenv("GEMINI_API_KEY")

# Page configuration
st.set_page_config(
    page_title="Consumer Rights Advisor",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Consumer Rights & E-Commerce Protection Advisor")
st.write("Ask questions about your consumer rights in India.")

# Project paths
DATA_PATH = os.path.join(BASE_DIR, "Consumer_Rights_Hybrid_RAG", "data")
QDRANT_PATH = os.path.join(BASE_DIR, "Consumer_Rights_Hybrid_RAG", "qdrant_db")

# Load saved chunks
with open(os.path.join(DATA_PATH, "chunks.json"), "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Load BM25 index
with open(os.path.join(DATA_PATH, "bm25_index.pkl"), "rb") as f:
    bm25 = pickle.load(f)

# Load embedding model
device = "cuda" if torch.cuda.is_available() else "cpu"

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device=device
)

# Connect Qdrant
@st.cache_resource
def get_qdrant_client():
    return QdrantClient(path=QDRANT_PATH)

client = get_qdrant_client()
collection_name = "consumer_rights_collection"

# Load reranker
reranker = CrossEncoder(
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    device=device
)

# Connect Gemini
if not api_key:
    st.error("GEMINI_API_KEY not found. Please configure your .env file.")
    st.stop()

gemini_client = genai.Client(api_key=api_key)


def hybrid_search(query, top_k=20):

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    ).tolist()

    dense_results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k
    ).points

    tokens = re.findall(r"\w+", query.lower())
    bm25_scores = bm25.get_scores(tokens)
    bm25_indices = bm25_scores.argsort()[-top_k:][::-1]

    fused_scores = {}

    for rank, result in enumerate(dense_results):
        idx = result.id
        fused_scores[idx] = fused_scores.get(idx, 0) + 1 / (60 + rank + 1)

    for rank, idx in enumerate(bm25_indices):
        fused_scores[int(idx)] = fused_scores.get(int(idx), 0) + 1 / (60 + rank + 1)

    top_indices = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )[:top_k]

    return [
        {
            "text": chunks[int(idx)]["text"],
            "source": chunks[int(idx)]["source"],
            "score": fused_scores[idx]
        }
        for idx in top_indices
        if 0 <= int(idx) < len(chunks)
    ]


def rerank_results(query, results):

    pairs = [
        [query, result["text"]]
        for result in results
    ]

    scores = reranker.predict(pairs)

    reranked = []

    for result, score in zip(results, scores):
        reranked.append({
            "text": result["text"],
            "source": result["source"],
            "rerank_score": float(score)
        })

    return sorted(
        reranked,
        key=lambda x: x["rerank_score"],
        reverse=True
    )


def generate_answer(query, context):

    prompt = f"""
You are an Indian Consumer Rights and E-Commerce Protection Assistant.

Answer using ONLY the legal context below.

Instructions:
1. Explain in simple English.
2. Identify relevant consumer rights.
3. Explain seller and platform obligations.
4. Suggest practical next steps.
5. Mention the source document names.
6. Do not invent legal provisions.
7. If information is insufficient, clearly say so.

Legal Context:
{context}

User Question:
{query}

Answer:
"""

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# User input
query = st.text_input(
    "Enter your consumer rights question:"
)

if st.button("Get Answer") and query:

    with st.spinner("Searching legal documents and generating your answer..."):

        hybrid_results = hybrid_search(query, top_k=20)

        final_results = rerank_results(
            query,
            hybrid_results
        )

        legal_results = [
            result for result in final_results
            if "RAG 1 -" not in result["source"]
        ]

        top_legal_results = legal_results[:5]

        context = "\n\n".join([
            f"Source: {result['source']}\nContent: {result['text']}"
            for result in top_legal_results
        ])

        if not context:
            st.warning("No relevant legal documents were found.")
        else:
            answer = generate_answer(query, context)

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Legal Sources")

            for result in top_legal_results:
                st.write("📄", result["source"])