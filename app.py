import os
import re
import json
import pickle

import numpy as np
import streamlit as st
import torch

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from google import genai

# =========================================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# =========================================================

st.set_page_config(
    page_title="Consumer Rights Protection Advisor",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Keep your existing Gemini key file.
ENV_PATH = os.path.join(BASE_DIR, "gemini.env")
load_dotenv(dotenv_path=ENV_PATH, override=True)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Keep your existing Consumer Rights data and Qdrant locations.
DATA_PATH = os.path.join(BASE_DIR, "Consumer_Rights_Hybrid_RAG", "data")
QDRANT_PATH = os.path.join(
    BASE_DIR, "Consumer_Rights_Hybrid_RAG", "qdrant_db"
)
COLLECTION_NAME = "consumer_rights_collection"

st.title("🛡️Consumer Rights Protection Advisor")
st.caption(
    "Hybrid RAG assistant for understanding consumer rights and "
    "e-commerce protection in India."
)


# =========================================================
# 2. CHECK AND LOAD PROJECT DATA
# =========================================================

chunks_path = os.path.join(DATA_PATH, "chunks.json")
bm25_path = os.path.join(DATA_PATH, "bm25_index.pkl")

if not os.path.exists(chunks_path):
    st.error(f"chunks.json was not found: {chunks_path}")
    st.stop()

if not os.path.exists(bm25_path):
    st.error(f"bm25_index.pkl was not found: {bm25_path}")
    st.stop()

with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

with open(bm25_path, "rb") as file:
    bm25 = pickle.load(file)

if not chunks:
    st.error("Your chunks.json file is empty.")
    st.stop()


# =========================================================
# 3. LOAD MODELS AND QDRANT
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Loading embedding and reranking models...")
def load_models():
    embedding_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device=DEVICE,
    )

    cross_encoder = CrossEncoder(
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        device=DEVICE,
    )

    return embedding_model, cross_encoder


@st.cache_resource
def get_qdrant_client():
    if not os.path.isdir(QDRANT_PATH):
        raise FileNotFoundError(
            f"Qdrant database folder was not found: {QDRANT_PATH}"
        )
    return QdrantClient(path=QDRANT_PATH)


try:
    embedding_model, reranker = load_models()
    qdrant_client = get_qdrant_client()

    available_collections = [
        item.name for item in qdrant_client.get_collections().collections
    ]

    if COLLECTION_NAME not in available_collections:
        st.error(
            f"Collection '{COLLECTION_NAME}' was not found. "
            f"Available collections: {available_collections}"
        )
        st.stop()

except Exception as error:
    st.error(f"Model or Qdrant initialization failed: {error}")
    st.stop()


# =========================================================
# 4. GEMINI CONFIGURATION
# =========================================================

if not GEMINI_API_KEY:
    st.error(
        "GEMINI_API_KEY was not found. Check gemini.env in the same "
        "folder as app.py."
    )
    st.stop()

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_MODEL = "gemini-3.5-flash-lite"


# =========================================================
# 5. CHAT STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_question = None


# =========================================================
# 6. SIDEBAR SETTINGS
# =========================================================

with st.sidebar:
    st.header("⚙️ Assistant Settings")

    st.success("Gemini API key loaded")
    st.caption(f"Qdrant collection: {COLLECTION_NAME}")

    st.divider()
    st.subheader("Advanced Retrieval Settings")

    use_query_rewriting = st.checkbox(
        "Enable Query Rewriting",
        value=True,
        help="Uses Gemini to turn the question into a clearer search query.",
    )

    fetch_k = st.slider(
        "Hybrid Candidates",
        min_value=5,
        max_value=40,
        value=20,
        step=5,
    )

    rerank_top_n = st.slider(
        "Cross-Encoder Rerank Top-N",
        min_value=3,
        max_value=20,
        value=10,
    )

    final_k = st.slider(
        "Final Chunks (MMR)",
        min_value=2,
        max_value=10,
        value=5,
    )

    lambda_mult = st.slider(
        "MMR Relevance vs Diversity",
        min_value=0.1,
        max_value=1.0,
        value=0.6,
        step=0.1,
        help="Higher values favor relevance; lower values favor diversity.",
    )

    show_sources = st.checkbox(
        "Show sources and pipeline trace",
        value=True,
    )

    st.divider()
    st.subheader("Chat Management")
    st.button(
        "🗑️ Clear Chat History",
        on_click=clear_chat,
        use_container_width=True,
    )


# =========================================================
# 7. QUERY REWRITING
# =========================================================

def rewrite_query(question):
    """Rewrite the user's question for better legal-document retrieval."""
    if not use_query_rewriting:
        return question

    prompt = f"""
You are a search-query optimizer for Indian consumer protection
and e-commerce laws.

Rewrite the user's question as one concise, standalone search query.
Keep important legal terms and section numbers.
Do not answer the question.
Return only the rewritten query.

User question: {question}
"""

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )

        rewritten = (response.text or "").strip()
        return rewritten if rewritten else question

    except Exception:
        # If Gemini is temporarily unavailable, continue with the
        # original question instead of stopping the complete RAG search.
        return question


# =========================================================
# 8. HYBRID SEARCH: DENSE + BM25 + RRF
# =========================================================

def hybrid_search(query, top_k=20):
    query_vector = embedding_model.encode(
        query,
        convert_to_numpy=True,
    ).tolist()

    dense_results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
    ).points

    query_tokens = re.findall(r"\w+", query.lower())
    sparse_scores = bm25.get_scores(query_tokens)

    bm25_indices = sparse_scores.argsort()[-top_k:][::-1]

    fused_scores = {}

    # Reciprocal Rank Fusion for dense results.
    for rank, result in enumerate(dense_results):
        try:
            chunk_index = int(result.id)
        except (TypeError, ValueError):
            continue

        fused_scores[chunk_index] = (
            fused_scores.get(chunk_index, 0)
            + 1 / (60 + rank + 1)
        )

    # Reciprocal Rank Fusion for BM25 results.
    for rank, index in enumerate(bm25_indices):
        chunk_index = int(index)
        fused_scores[chunk_index] = (
            fused_scores.get(chunk_index, 0)
            + 1 / (60 + rank + 1)
        )

    ranked_indices = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True,
    )[:top_k]

    results = []

    for index in ranked_indices:
        if 0 <= index < len(chunks):
            item = chunks[index]
            results.append({
                "text": item.get("text", ""),
                "source": item.get("source", "Unknown source"),
                "score": fused_scores[index],
            })

    return results


# =========================================================
# 9. CROSS-ENCODER RERANKING
# =========================================================

def rerank_results(query, results, top_n=10):
    if not results:
        return []

    pairs = [
        [query, item["text"]]
        for item in results
    ]

    scores = reranker.predict(pairs)

    reranked = []

    for item, score in zip(results, scores):
        reranked.append({
            "text": item["text"],
            "source": item["source"],
            "rerank_score": float(score),
        })

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    return reranked[:top_n]


# =========================================================
# 10. MAXIMAL MARGINAL RELEVANCE (MMR)
# =========================================================

def apply_mmr(query, results, k=5, diversity=0.6):
    """
    Select relevant chunks while reducing repeated information.
    Uses the same embedding model as the Consumer Rights project.
    """
    if not results:
        return []

    if len(results) <= k:
        return results

    query_vector = embedding_model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    document_vectors = embedding_model.encode(
        [item["text"] for item in results],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    relevance_scores = document_vectors @ query_vector

    selected = [int(np.argmax(relevance_scores))]
    remaining = [
        index for index in range(len(results))
        if index not in selected
    ]

    while len(selected) < k and remaining:
        best_index = None
        best_score = -float("inf")

        for index in remaining:
            similarity_to_selected = max(
                float(document_vectors[index] @ document_vectors[chosen])
                for chosen in selected
            )

            mmr_score = (
                diversity * float(relevance_scores[index])
                - (1 - diversity) * similarity_to_selected
            )

            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index

        selected.append(best_index)
        remaining.remove(best_index)

    return [results[index] for index in selected]


# =========================================================
# 11. COMPLETE RETRIEVAL PIPELINE
# =========================================================

def advanced_retrieve(question):
    rewritten_question = rewrite_query(question)

    hybrid_results = hybrid_search(
        rewritten_question,
        top_k=fetch_k,
    )

    reranked_results = rerank_results(
        rewritten_question,
        hybrid_results,
        top_n=min(rerank_top_n, len(hybrid_results)),
    )

    final_results = apply_mmr(
        rewritten_question,
        reranked_results,
        k=min(final_k, len(reranked_results)),
        diversity=lambda_mult,
    )

    debug_info = {
        "original_query": question,
        "rewritten_query": rewritten_question,
        "hybrid_count": len(hybrid_results),
        "reranked_count": len(reranked_results),
        "final_count": len(final_results),
    }

    return final_results, debug_info


# =========================================================
# 12. GENERATE GROUNDED ANSWER WITH GEMINI
# =========================================================

def generate_answer(question, results):
    context = "\n\n".join(
        [
            f"Source: {item['source']}\n"
            f"Content: {item['text']}"
            for item in results
        ]
    )

    prompt = f"""
You are an Indian Consumer Rights and E-Commerce Protection Assistant.

Answer the user's question using ONLY the retrieved legal context below.

Instructions:
1. Explain in simple English.
2. Identify relevant consumer rights when the context supports them.
3. Explain seller or platform responsibilities only when supported by context.
4. Give practical next steps only when supported by the context.
5. Mention the source document names used.
6. Do not invent legal sections, rules, deadlines, fees, or penalties.
7. If the context does not contain the answer, clearly say:
   "I could not find sufficient information in the provided documents."
8. This is general legal information, not a substitute for legal advice.

Retrieved Legal Context:
{context}

User Question:
{question}

Answer:
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )

    return response.text or "The model returned an empty response."


# =========================================================
# 13. CHAT INTERFACE
# =========================================================

st.subheader("💬 Ask Your Consumer Rights Question")

st.write(
    "Ask about consumer rights, online shopping, misleading advertisements, "
    "e-commerce complaints, refunds, or hidden subscription traps."
)

sample_questions = [
    "What are the six rights of consumers in India?",
    "What is a hidden subscription trap?",
    "What can a consumer do if an online seller refuses a refund?",
    "What is the difference between basket sneaking and drip pricing?",
]

sample_columns = st.columns(2)

for index, sample in enumerate(sample_questions):
    with sample_columns[index % 2]:
        if st.button(
            sample,
            key=f"sample_question_{index}",
            use_container_width=True,
        ):
            st.session_state.pending_question = sample


# Display previous conversation.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_question = st.chat_input("Type your consumer rights question...")

if st.session_state.pending_question:
    user_question = st.session_state.pending_question
    st.session_state.pending_question = None


if user_question:
    st.session_state.messages.append({
        "role": "user",
        "content": user_question,
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Rewriting query → Hybrid Search → Reranking → MMR → Gemini..."
            ):
                final_results, debug_info = advanced_retrieve(user_question)

                if not final_results:
                    answer = (
                        "I could not find sufficient information in the "
                        "provided Consumer Rights documents."
                    )
                else:
                    answer = generate_answer(
                        user_question,
                        final_results,
                    )

            st.markdown(answer)

            if show_sources:
                with st.expander("🛠️ RAG Pipeline Trace"):
                    st.write(
                        f"**Original query:** {debug_info['original_query']}"
                    )
                    st.write(
                        f"**Rewritten query:** {debug_info['rewritten_query']}"
                    )
                    st.write(
                        f"**Hybrid candidates:** {debug_info['hybrid_count']}"
                    )
                    st.write(
                        f"**After reranking:** {debug_info['reranked_count']}"
                    )
                    st.write(
                        f"**Final MMR chunks:** {debug_info['final_count']}"
                    )

                with st.expander(
                    f"📚 View Retrieved Legal Sources ({len(final_results)})"
                ):
                    for index, item in enumerate(final_results, start=1):
                        st.markdown(f"**Passage {index}**")
                        st.caption(f"Source: {item['source']}")
                        st.write(item["text"])
                        st.divider()

        except Exception as error:
            answer = (
                "I could not complete the request. Please try again. "
                "If the issue continues, check the error details below."
            )
            st.error(f"Error details: {error}")
            st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
    })


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()
st.caption(
    "Consumer Rights Hybrid RAG | Dense Qdrant Search + BM25 + RRF "
    "+ Cross-Encoder Reranking + MMR + Gemini"
)
