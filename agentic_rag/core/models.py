"""Plain value types passed between components. Standard library only; all frozen."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = ["Chunk", "DocumentRecord", "ParsedDocument", "PipelineAnswer", "ScoredChunk"]

Scalar = str | int | float | bool


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Text extracted from a file. ``pages`` holds the text of each page when the format has pages."""

    text: str
    pages: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Chunk:
    """The unit of retrieval. ``id`` is derived from the document id, the position and the chunking recipe."""

    id: str
    document_id: str
    index: int
    text: str
    document_name: str
    page: int | None = None
    metadata: Mapping[str, Scalar] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    id: str
    name: str
    content_sha256: str
    content_type: str
    chunk_count: int
    embedding_model: str
    index_version: str = ""


@dataclass(frozen=True, slots=True)
class PipelineAnswer:
    """The answer text, the chunk ids it cites, and every chunk the model was shown."""

    text: str
    cited_chunk_ids: tuple[str, ...]
    retrieved: tuple[ScoredChunk, ...]
 