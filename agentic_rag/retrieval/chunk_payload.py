"""How a chunk is laid out as a flat record. Every store uses the same field names."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agentic_rag.core.models import Chunk, DocumentRecord

__all__ = ["MAX_LISTED_DOCUMENTS", "document_record", "from_payload", "to_payload"]

MAX_LISTED_DOCUMENTS = 16_000  # Milvus returns at most 16,384 rows from one query


def to_payload(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "chunk_index": chunk.index,
        "page": -1 if chunk.page is None else chunk.page,
        "text": chunk.text,
        "document_name": chunk.document_name,
        "metadata": dict(chunk.metadata),
    }


def from_payload(payload: Mapping[str, Any]) -> Chunk:
    page = int(payload["page"])
    return Chunk(
        id=payload["chunk_id"],
        document_id=payload["document_id"],
        index=int(payload["chunk_index"]),
        text=payload["text"],
        document_name=payload["document_name"],
        page=None if page < 0 else page,
        metadata=dict(payload["metadata"]),
    )


def document_record(payload: Mapping[str, Any]) -> DocumentRecord:
    """The record stored with chunk 0 of a document."""
    metadata = payload["metadata"]
    return DocumentRecord(
        id=payload["document_id"],
        name=payload["document_name"],
        content_sha256=str(metadata.get("content_sha256", "")),
        content_type=str(metadata.get("content_type", "")),
        chunk_count=int(metadata.get("chunk_count", 0)),
        embedding_model=str(metadata.get("embedding_model", "")),
        index_version=str(metadata.get("index_version", "")),
    )
