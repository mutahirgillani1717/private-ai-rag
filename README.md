# Private AI Document Intelligence (Local RAG)

A 100% local, privacy-first enterprise Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **Ollama**, **ChromaDB**, **SentenceTransformers**, and **BM25**. No documents, embeddings, or prompts leave the machine.

## Architecture

Files (PDF, DOCX, XLSX, TXT, MD)
  -> Ingestion & Chunking (SHA-256 dedup, PyMuPDF, OCR fallback)
  -> ChromaDB (all-MiniLM-L6-v2) + BM25Okapi
  -> Hybrid RRF + Metadata Filters (+ optional Cross-Encoder Reranker)
  -> Ollama (llama3.2:3b) -> SSE Stream + [Source N] Citations
  -> Dark-Mode Web UI (/)

## Key Features

- **Zero-Egress Privacy:** Local Ollama (llama3.2:3b), persistent ChromaDB, and HF_HUB_OFFLINE=1.
- **Hybrid Retrieval (RRF):** Dense vector search fused with BM25Okapi keyword search.
- **Cross-Encoder Reranking:** Optional ms-marco-MiniLM-L6-v2 reranking toggle.
- **Metadata Filtering:** Filter by file_hash or file_type.
- **Multi-Turn Memory & Citations:** Recent chat history, SSE streaming, and [Source N] cards.

## Quickstart

1. Pull the model: ollama pull llama3.2:3b
2. Launch offline: .\start.ps1
3. Open http://127.0.0.1:8000/ or http://127.0.0.1:8000/docs

## Endpoints

- GET /health
- POST /documents/upload
- GET /documents
- DELETE /documents/{file_hash}
- POST /query
- POST /query/stream
