"""Adds, lists and deletes documents."""

from __future__ import annotations

import asyncio
import base64
import binascii
import dataclasses
import hashlib
import logging
import re
import weakref
from collections.abc import Sequence
from pathlib import PurePosixPath

from agentic_rag.core.cache import SharedCache
from agentic_rag.core.errors import (
    DeadlineExceeded,
    DocumentEmpty,
    DocumentNotFound,
    DocumentParseFailed,
    EmbeddingFailed,
    LimitExceeded,
    PayloadTooLarge,
    RagError,
    UnsupportedFileType,
    ValidationFailed,
)
from agentic_rag.core.interfaces import DocumentParser, Embedder, VectorStore
from agentic_rag.core.models import Chunk, DocumentRecord
from agentic_rag.core.schemas import DeleteResult, DocumentInfo, DocumentList, IngestResult
from agentic_rag.core.settings import Settings
from agentic_rag.core.worker_pool import WorkerPool
from agentic_rag.ingestion.chunking import RecursiveChunker
from agentic_rag.ingestion.parsing import MarkItDownParser, PdfParser, TextParser

__all__ = ["DocumentService"]

logger = logging.getLogger(__name__)

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")
_DOCUMENT_ID = re.compile(r"^doc_[0-9a-f]{32}$")  # the only shape this service issues
_CLEANUP_SECONDS = 5.0


class DocumentService:
    def __init__(
        self,
        *,
        settings: Settings,
        cache: SharedCache,
        store: VectorStore,
        embedder: Embedder,
    ) -> None:
        self._settings = settings
        self._cache = cache
        self._store = store
        self._embedder = embedder
        self._chunker = RecursiveChunker(max_chars=settings.chunk_max_chars, overlap_chars=settings.chunk_overlap_chars)
        parsers: list[DocumentParser] = [TextParser(), PdfParser(max_pages=settings.pdf_max_pages), MarkItDownParser()]
        self._parsers = {extension: parser for parser in parsers for extension in parser.extensions}
        self._slots = asyncio.Semaphore(settings.max_concurrent_ingests)
        self._workers = WorkerPool(settings.max_concurrent_ingests, max_waiting=settings.max_concurrent_ingests)
        # One lock per document being changed; an entry disappears with the last task that holds it.
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    def check_upload(self, name: str, data: bytes) -> str:
        """Refuse at once what can never be indexed. Returns the cleaned file name."""
        name = _clean_name(name)
        extension = PurePosixPath(name).suffix.lower()
        if extension not in self._parsers:
            raise UnsupportedFileType(details={"extension": extension, "supported": sorted(self._parsers)})
        if len(data) > self._settings.max_upload_bytes:
            raise PayloadTooLarge(details={"max_bytes": self._settings.max_upload_bytes})
        if not data:
            raise DocumentEmpty("the file is empty")
        return name

    async def ingest(self, name: str, data: bytes) -> IngestResult:
        name = self.check_upload(name, data)
        extension = PurePosixPath(name).suffix.lower()
        parser = self._parsers[extension]
        # The id covers what the parser sees: the same bytes as .txt and as .html are different documents.
        document_id = "doc_" + hashlib.sha256(extension.encode() + b"\0" + data).hexdigest()[:32]
        index_version = f"{self._chunker.version}+{parser.version}"
        async with self._slots, self._lock(document_id):
            existing = await self._store.get_document(document_id)
            if existing and (existing.embedding_model, existing.index_version) == (
                self._embedder.model_id,
                index_version,
            ):
                return IngestResult(document=_info(existing), created=False, chunks_indexed=existing.chunk_count)
            chunks = await self._workers.run(self._parse_and_chunk, parser, data, extension, name, document_id)
            record = DocumentRecord(
                id=document_id,
                name=name,
                content_sha256=hashlib.sha256(data).hexdigest(),
                content_type=extension,
                chunk_count=len(chunks),
                embedding_model=self._embedder.model_id,
                index_version=index_version,
            )
            chunks = _with_record(chunks, record)
            vectors = await self._embed([chunk.text for chunk in chunks])
            await self._store.ensure_ready(dimension=self._embedder.dimension, embedding_model=self._embedder.model_id)
            await self._write(document_id, chunks, vectors, is_new=existing is None)
        await self._cache.index_changed()
        return IngestResult(document=_info(record), created=True, chunks_indexed=len(chunks))

    async def ingest_with_deadline(self, name: str, data: bytes) -> IngestResult:
        try:
            async with asyncio.timeout(self._settings.ingest_deadline_seconds):
                return await self.ingest(name, data)
        except TimeoutError as exc:
            raise DeadlineExceeded("the document could not be indexed in time") from exc

    async def get(self, document_id: str) -> DocumentInfo:
        _require_known_shape(document_id)
        record = await self._store.get_document(document_id)
        if record is None:
            raise DocumentNotFound()
        return _info(record)

    async def list_page(self, *, limit: int, page_token: str | None) -> DocumentList:
        if not 1 <= limit <= self._settings.max_page_size:
            raise ValidationFailed(details={"max_page_size": self._settings.max_page_size})
        offset = _decode_token(page_token)
        records = await self._store.list_documents(offset=offset, limit=limit + 1)
        has_more = len(records) > limit
        return DocumentList(
            items=[_info(record) for record in records[:limit]],
            next_page_token=_encode_token(offset + limit) if has_more else None,
        )

    async def delete(self, document_id: str) -> DeleteResult:
        _require_known_shape(document_id)
        async with self._lock(document_id):
            deleted = await self._store.delete_document(document_id)
        if deleted == 0:
            raise DocumentNotFound()
        await self._cache.index_changed()
        return DeleteResult(document_id=document_id, chunks_deleted=deleted)

    def _lock(self, document_id: str) -> asyncio.Lock:
        return self._locks.setdefault(document_id, asyncio.Lock())

    async def _write(
        self, document_id: str, chunks: Sequence[Chunk], vectors: Sequence[list[float]], *, is_new: bool
    ) -> None:
        """Chunk 0 carries the document record, so it is written last: until then the document does not exist, and
        a retry after a failure does the whole job again."""
        try:
            if len(chunks) > 1:
                await self._store.upsert(chunks[1:], vectors[1:])
            await self._store.delete_document(document_id, keep_chunk_ids={chunk.id for chunk in chunks})
            await self._store.upsert(chunks[:1], vectors[:1])
        except BaseException:
            if is_new:
                await self._discard(document_id)
            raise

    async def _discard(self, document_id: str) -> None:
        """Remove what a failed ingest wrote, so it cannot be found without being listed."""
        try:
            async with asyncio.timeout(_CLEANUP_SECONDS):
                await self._store.delete_document(document_id)
        except Exception:  # must not hide the failure that led here
            logger.exception("could not discard the chunks of a failed ingest")

    def _parse_and_chunk(
        self, parser: DocumentParser, data: bytes, extension: str, name: str, document_id: str
    ) -> list[Chunk]:
        try:
            document = parser.parse(data, extension=extension)
        except RagError:
            raise
        except Exception as exc:
            raise DocumentParseFailed() from exc
        too_long = LimitExceeded(details={"max_chunks_per_document": self._settings.max_chunks_per_document})
        # Refuse text that cannot fit before spending time on splitting it.
        visible = sum(len(word) for word in document.text.split())
        if visible > self._settings.max_chunks_per_document * self._chunker.max_chars:
            raise too_long
        chunks = self._chunker.chunk(document, document_id=document_id, document_name=name)
        if not chunks:
            raise DocumentEmpty()
        if len(chunks) > self._settings.max_chunks_per_document:
            raise too_long
        return chunks

    async def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        size = self._settings.embed_batch_size
        slots = asyncio.Semaphore(self._settings.max_concurrent_embed_batches)

        async def embed(batch: Sequence[str]) -> list[list[float]]:
            async with slots:
                return await self._embedder.embed_documents(batch)

        try:
            async with asyncio.TaskGroup() as group:  # the first failure cancels the other batches
                tasks = [group.create_task(embed(texts[i : i + size])) for i in range(0, len(texts), size)]
        except BaseExceptionGroup as failures:
            raise failures.exceptions[0] from None
        vectors = [vector for task in tasks for vector in task.result()]
        if len(vectors) != len(texts) or any(len(vector) != self._embedder.dimension for vector in vectors):
            raise EmbeddingFailed("the embedder returned the wrong number or size of vectors")
        return vectors


def _clean_name(name: str) -> str:
    """A display name: no directories, no control characters, at most 255 characters."""
    base = _CONTROL_CHARACTERS.sub("", PurePosixPath(name.replace("\\", "/")).name).strip()
    if not base or base in {".", ".."}:
        raise ValidationFailed("the file name is empty")
    return base[:255]


def _require_known_shape(document_id: str) -> None:
    if not _DOCUMENT_ID.fullmatch(document_id):
        raise DocumentNotFound()


def _with_record(chunks: Sequence[Chunk], record: DocumentRecord) -> list[Chunk]:
    fields = dataclasses.asdict(record)
    metadata = {key: fields[key] for key in fields if key not in {"id", "name"}}
    return [dataclasses.replace(chunk, metadata={**chunk.metadata, **metadata}) for chunk in chunks]


def _info(record: DocumentRecord) -> DocumentInfo:
    return DocumentInfo(
        id=record.id,
        name=record.name,
        content_sha256=record.content_sha256,
        content_type=record.content_type,
        chunk_count=record.chunk_count,
        embedding_model=record.embedding_model,
    )


def _encode_token(offset: int) -> str:
    return base64.urlsafe_b64encode(f"o:{offset}".encode()).decode().rstrip("=")


def _decode_token(token: str | None) -> int:
    if token is None:
        return 0
    try:
        prefix, _, number = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode().partition(":")
        offset = int(number)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise ValidationFailed("the page token is not valid") from None
    if prefix != "o" or offset < 0:
        raise ValidationFailed("the page token is not valid")
    return offset
