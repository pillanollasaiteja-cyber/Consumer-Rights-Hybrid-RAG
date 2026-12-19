Consumer Rights Hybrid RAG Assistant

An AI-powered Consumer Rights Assistant that uses Hybrid Retrieval-Augmented Generation (RAG) to answer consumer-related legal queries using authentic legal documents.

Project Overview

This project combines sparse and dense retrieval techniques to retrieve relevant information from consumer protection laws, rules, regulations, and legal documents.

Architecture

User Query → Query Processing → Hybrid Retrieval → Reciprocal Rank Fusion (RRF) → Reranking → Context Building → LLM → Answer with Sources

Technologies Used

- Python
- LangChain
- Streamlit
- Qdrant Vector Database
- BM25 Sparse Retrieval
- Dense Vector Embeddings
- Reciprocal Rank Fusion (RRF)
- MMR Reranking
- Large Language Models (LLMs)

Key Features

- Hybrid search combining keyword and semantic retrieval.
- Legal document processing and chunking.
- Dense vector search and BM25 retrieval.
- Reciprocal Rank Fusion for combining search results.
- Reranking for improved relevance.
- Context-aware AI responses.
- Retrieved legal source references.

Project Structure

Consumer-Rights-Hybrid-RAG/
├── Consumer_Rights_Hybrid_RAG/
├── app.py
├── app_backup.py
├── requirements.txt
└── .gitignore

Installation

git clone https://github.com/pillanollasaiteja-cyber/Consumer-Rights-Hybrid-RAG.git

cd Consumer-Rights-Hybrid-RAG

pip install -r requirements.txt

Configure your API credentials using environment variables before running the application.

Run the Application

streamlit run app.py

Project Goal

To make consumer protection laws and legal information easier to access through an AI-powered conversational interface.

Disclaimer

This project is intended for educational and informational purposes. It does not replace professional legal advice.

Author

Developed as an AI-powered Hybrid RAG project.
