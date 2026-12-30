import re
from typing import List, Dict, Any, Optional

from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.core.chunking import DocumentChunk
from app.core.vectorstore import VectorStore


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


class HybridRetriever:
    def __init__(self, vectorstore: VectorStore) -> None:
        self.vectorstore = vectorstore
        self._chunks: List[DocumentChunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._reranker = None
        self.refresh_index()

    def refresh_index(self) -> None:
        self._chunks = self.vectorstore.get_all_chunks()
        if self._chunks:
            tokenized_corpus = [_tokenize(c.content) for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
        return self._reranker

    def _matches_filter(
        self,
        metadata: Dict[str, Any],
        file_hash: Optional[str] = None,
        file_type: Optional[str] = None,
    ) -> bool:
        if file_hash and metadata.get("file_hash") != file_hash:
            return False
        if file_type and metadata.get("file_type", "").lower() != file_type.lower():
            return False
        return True

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        file_hash: Optional[str] = None,
        file_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self._bm25 or not self._chunks:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        hits: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                continue
            chunk = self._chunks[idx]
            if not self._matches_filter(chunk.metadata, file_hash, file_type):
                continue
            hits.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "bm25_score": round(float(scores[idx]), 4),
                }
            )
            if len(hits) >= top_k:
                break
        return hits

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        rrf_k: int = 60,
        file_hash: Optional[str] = None,
        file_type: Optional[str] = None,
        use_reranker: bool = False,
    ) -> List[Dict[str, Any]]:
        settings = get_settings()
        k = top_k or settings.TOP_K
        w_dense = settings.HYBRID_ALPHA if alpha is None else alpha
        w_sparse = 1.0 - w_dense

        # Fetch a wider candidate pool for filtering & optional reranking
        candidate_k = max(k * 4, 20)
        raw_dense = self.vectorstore.search(query, top_k=candidate_k)
        dense_hits = [
            h for h in raw_dense
            if self._matches_filter(h.get("metadata", {}), file_hash, file_type)
        ][:candidate_k]

        sparse_hits = self._bm25_search(
            query,
            top_k=candidate_k,
            file_hash=file_hash,
            file_type=file_type,
        )

        fused: Dict[str, Dict[str, Any]] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            if cid not in fused:
                fused[cid] = {
                    "chunk_id": cid,
                    "content": hit["content"],
                    "metadata": hit["metadata"],
                    "rrf_score": 0.0,
                    "dense_score": hit.get("score"),
                    "bm25_score": None,
                    "rerank_score": None,
                }
            fused[cid]["rrf_score"] += w_dense * (1.0 / (rrf_k + rank))

        for rank, hit in enumerate(sparse_hits, start=1):
            cid = hit["chunk_id"]
            if cid not in fused:
                fused[cid] = {
                    "chunk_id": cid,
                    "content": hit["content"],
                    "metadata": hit["metadata"],
                    "rrf_score": 0.0,
                    "dense_score": None,
                    "bm25_score": hit.get("bm25_score"),
                    "rerank_score": None,
                }
            else:
                fused[cid]["bm25_score"] = hit.get("bm25_score")
            fused[cid]["rrf_score"] += w_sparse * (1.0 / (rrf_k + rank))

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)

        if use_reranker and ranked:
            pool = ranked[: max(k * 3, 10)]
            reranker = self._get_reranker()
            pairs = [(query, item["content"]) for item in pool]
            scores = reranker.predict(pairs)
            for item, score in zip(pool, scores):
                item["rerank_score"] = round(float(score), 4)
            ranked = sorted(pool, key=lambda x: x["rerank_score"], reverse=True)

        final_hits = ranked[:k]
        for item in final_hits:
            item["rrf_score"] = round(item["rrf_score"], 5)

        return final_hits
