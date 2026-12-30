import json
import shutil
from pathlib import Path
from typing import Optional, List, Dict

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.ingestion import SUPPORTED_EXTENSIONS, compute_file_hash, load_document
from app.core.chunking import chunk_documents
from app.core.vectorstore import VectorStore
from app.core.retriever import HybridRetriever
from app.core.llm import LocalRAGGenerator, _format_sources


settings = get_settings()

app = FastAPI(
    title=settings.APP_NAME,
    version="1.1.0",
    description="Local, privacy-first enterprise RAG API powered by Ollama, ChromaDB, Hybrid Retrieval (Dense + BM25), Cross-Encoder Reranking, Metadata Filtering, Conversation Memory, and OCR.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vectorstore = VectorStore()
retriever = HybridRetriever(vectorstore)
generator = LocalRAGGenerator()


class ChatTurn(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Question to ask your documents.")
    top_k: Optional[int] = Field(None, ge=1, le=20)
    alpha: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Weight for dense vector search (1-alpha goes to BM25).",
    )
    file_hash: Optional[str] = Field(None, description="Restrict search to a single document hash.")
    file_type: Optional[str] = Field(None, description="Restrict search to a file type (pdf, md, docx, txt, xlsx).")
    use_reranker: bool = Field(False, description="Enable Cross-Encoder reranking on top of RRF results.")
    history: Optional[List[ChatTurn]] = Field(default=None, description="Recent chat turns for follow-up questions.")


@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(Path(__file__).resolve().parent.parent / "static" / "index.html")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "app_name": settings.APP_NAME,
        "llm_model": settings.OLLAMA_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "total_chunks": vectorstore.count(),
        "total_documents": len(vectorstore.get_all_documents()),
    }


@app.post("/documents/upload")
def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    dest_path = settings.upload_path / file.filename
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    file_hash = compute_file_hash(dest_path)
    if vectorstore.has_file_hash(file_hash):
        return {
            "status": "duplicate_skipped",
            "filename": file.filename,
            "file_hash": file_hash,
            "chunks_indexed": 0,
        }

    raw_docs = load_document(dest_path)
    chunks = chunk_documents(raw_docs)
    added = vectorstore.add_chunks(chunks)
    retriever.refresh_index()

    return {
        "status": "indexed",
        "filename": file.filename,
        "file_hash": file_hash,
        "pages_loaded": len(raw_docs),
        "chunks_indexed": added,
    }


@app.get("/documents")
def list_documents():
    docs = vectorstore.get_all_documents()
    return {"count": len(docs), "documents": docs}


@app.delete("/documents/{file_hash}")
def delete_document(file_hash: str):
    if not vectorstore.has_file_hash(file_hash):
        raise HTTPException(status_code=404, detail=f"Document hash '{file_hash}' not found.")

    vectorstore.delete_by_file_hash(file_hash)
    retriever.refresh_index()
    return {"status": "deleted", "file_hash": file_hash}


@app.post("/query")
def query_documents(payload: QueryRequest):
    history_dicts: Optional[List[Dict[str, str]]] = (
        [t.model_dump() for t in payload.history] if payload.history else None
    )
    chunks = retriever.retrieve(
        query=payload.query,
        top_k=payload.top_k,
        alpha=payload.alpha,
        file_hash=payload.file_hash,
        file_type=payload.file_type,
        use_reranker=payload.use_reranker,
    )
    result = generator.generate(payload.query, chunks, history=history_dicts)
    return {
        "query": payload.query,
        **result,
    }


@app.post("/query/stream")
def query_documents_stream(payload: QueryRequest):
    history_dicts: Optional[List[Dict[str, str]]] = (
        [t.model_dump() for t in payload.history] if payload.history else None
    )
    chunks = retriever.retrieve(
        query=payload.query,
        top_k=payload.top_k,
        alpha=payload.alpha,
        file_hash=payload.file_hash,
        file_type=payload.file_type,
        use_reranker=payload.use_reranker,
    )
    sources = _format_sources(chunks)

    def event_generator():
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
        for token in generator.generate_stream(payload.query, chunks, history=history_dicts):
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
