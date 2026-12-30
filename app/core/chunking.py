from dataclasses import dataclass, field
from typing import List, Dict, Any

from app.core.config import get_settings
from app.core.ingestion import RawDocument


@dataclass
class DocumentChunk:
    chunk_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _split_text_recursive(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: List[str] | None = None,
) -> List[str]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Pick the coarsest separator that actually appears in text
    chosen_sep = ""
    for sep in separators:
        if sep == "" or sep in text:
            chosen_sep = sep
            break

    next_separators = separators[separators.index(chosen_sep) + 1 :] if chosen_sep else []

    if chosen_sep:
        parts = text.split(chosen_sep)
    else:
        parts = list(text)

    chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    for part in parts:
        piece = part if chosen_sep == "" else part
        piece_len = len(piece) + (len(chosen_sep) if current_parts else 0)

        if piece_len > chunk_size and len(piece) > chunk_size and next_separators:
            # Flush current buffer first
            if current_parts:
                chunks.append(chosen_sep.join(current_parts).strip())
                current_parts = []
                current_len = 0
            # Recursively split the oversized piece
            chunks.extend(_split_text_recursive(piece, chunk_size, chunk_overlap, next_separators))
            continue

        if current_len + piece_len > chunk_size and current_parts:
            merged = chosen_sep.join(current_parts).strip()
            if merged:
                chunks.append(merged)

            # Build overlap tail from the end of current_parts
            overlap_parts: List[str] = []
            overlap_len = 0
            for prev in reversed(current_parts):
                add_len = len(prev) + (len(chosen_sep) if overlap_parts else 0)
                if overlap_len + add_len <= chunk_overlap:
                    overlap_parts.insert(0, prev)
                    overlap_len += add_len
                else:
                    break
            current_parts = overlap_parts
            current_len = overlap_len

        current_parts.append(piece)
        current_len += len(piece) + (len(chosen_sep) if len(current_parts) > 1 else 0)

    if current_parts:
        merged = chosen_sep.join(current_parts).strip()
        if merged:
            chunks.append(merged)

    return chunks


def chunk_documents(
    documents: List[RawDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[DocumentChunk]:
    settings = get_settings()
    size = chunk_size or settings.CHUNK_SIZE
    overlap = chunk_overlap or settings.CHUNK_OVERLAP

    all_chunks: List[DocumentChunk] = []

    for doc in documents:
        texts = _split_text_recursive(doc.content, chunk_size=size, chunk_overlap=overlap)
        file_hash = doc.metadata.get("file_hash", "unknown")
        page = doc.metadata.get("page", 1)

        for idx, text in enumerate(texts):
            chunk_id = f"{file_hash}_p{page}_c{idx}"
            meta = dict(doc.metadata)
            meta["chunk_index"] = idx
            meta["char_count"] = len(text)
            all_chunks.append(DocumentChunk(chunk_id=chunk_id, content=text, metadata=meta))

    return all_chunks
