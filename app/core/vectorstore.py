from typing import List, Dict, Any, Optional

import chromadb
from chromadb.utils import embedding_functions

from app.core.config import get_settings
from app.core.chunking import DocumentChunk


class VectorStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = chromadb.PersistentClient(path=str(settings.vectordb_path))
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def has_file_hash(self, file_hash: str) -> bool:
        results = self.collection.get(
            where={"file_hash": file_hash},
            limit=1,
            include=[],
        )
        return len(results.get("ids", [])) > 0

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        settings = get_settings()
        k = top_k or settings.TOP_K

        query_kwargs: Dict[str, Any] = {
            "query_texts": [query],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        results = self.collection.query(**query_kwargs)

        hits: List[Dict[str, Any]] = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "content": doc,
                    "metadata": meta,
                    # Cosine distance -> similarity score in [0, 1]
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return hits

    def get_all_documents(self) -> List[Dict[str, Any]]:
        data = self.collection.get(include=["metadatas"])
        seen: Dict[str, Dict[str, Any]] = {}

        for meta in data.get("metadatas", []):
            file_hash = meta.get("file_hash")
            if not file_hash:
                continue
            if file_hash not in seen:
                seen[file_hash] = {
                    "source": meta.get("source", "unknown"),
                    "file_hash": file_hash,
                    "file_type": meta.get("file_type", "unknown"),
                    "total_pages": meta.get("total_pages", 1),
                    "chunk_count": 0,
                }
            seen[file_hash]["chunk_count"] += 1

        return list(seen.values())

    def get_all_chunks(self) -> List[DocumentChunk]:
        data = self.collection.get(include=["documents", "metadatas"])
        chunks: List[DocumentChunk] = []
        for chunk_id, doc, meta in zip(
            data.get("ids", []),
            data.get("documents", []),
            data.get("metadatas", []),
        ):
            chunks.append(DocumentChunk(chunk_id=chunk_id, content=doc, metadata=meta))
        return chunks

    def delete_by_file_hash(self, file_hash: str) -> None:
        self.collection.delete(where={"file_hash": file_hash})

    def count(self) -> int:
        return self.collection.count()
