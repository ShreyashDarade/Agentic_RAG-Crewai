"""What a component with more than one implementation must provide. Implementations raise ``RagError`` subclasses, never
a dependency's own exception. The language model has no interface here: it is a CrewAI ``BaseLLM``."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Protocol

from agentic_rag.core.models import Chunk, DocumentRecord, ParsedDocument, PipelineAnswer, ScoredChunk

__all__ = ["AnswerPipeline", "DocumentParser", "Embedder", "VectorStore"]


class Embedder(Protocol):
    """Raises ``EmbeddingFailed`` or ``UpstreamRateLimited``."""

    @property
    def model_id(self) -> str:
        """Changes whenever the vectors would change; stored with the index to detect a mismatch."""
        ...

    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order, each of length ``dimension``."""
        ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def aclose(self) -> None: ...


class VectorStore(Protocol):
    """Stores chunks and searches them. Raises ``VectorStoreUnavailable`` or ``VectorStoreError``.

    A document exists once its chunk 0 is stored: that chunk carries the document record.
    """

    async def ensure_ready(self, *, dimension: int, embedding_model: str) -> None:
        """Create the collection if absent. Raises ``IndexIncompatible`` if it was built for another model."""
        ...

    async def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...

    async def delete_document(self, document_id: str, *, keep_chunk_ids: Collection[str] = ()) -> int:
        """Delete the document's chunks except ``keep_chunk_ids``; return how many were deleted."""
        ...

    async def search(
        self, text: str, vector: Sequence[float], *, limit: int, document_ids: Sequence[str] | None = None
    ) -> list[ScoredChunk]:
        """Best first. Stores that support it combine keyword (BM25) and vector search."""
        ...

    async def get_document(self, document_id: str) -> DocumentRecord | None: ...

    async def list_documents(self, *, offset: int, limit: int) -> list[DocumentRecord]:
        """Ordered by document id."""
        ...

    async def check(self) -> None:
        """Return if the store answers; raise otherwise."""
        ...

    async def aclose(self) -> None: ...


class DocumentParser(Protocol):
    """Parses a family of files. Called in a worker thread."""

    @property
    def extensions(self) -> frozenset[str]:
        """Lower case with the dot, for example ``{".pdf"}``."""
        ...

    @property
    def version(self) -> str:
        """Change it when the extracted text would change; re-uploads are then indexed again."""
        ...

    def parse(self, data: bytes, *, extension: str) -> ParsedDocument:
        """Raises ``DocumentParseFailed``, ``DocumentEmpty`` or ``LimitExceeded``."""
        ...


class AnswerPipeline(Protocol):
    """Answers a question from what it retrieves. Raises ``ModelFailed`` or ``ModelOutputInvalid``."""

    @property
    def name(self) -> str: ...

    async def answer(
        self, question: str, *, top_k: int, document_ids: Sequence[str] | None = None
    ) -> PipelineAnswer: ...
 