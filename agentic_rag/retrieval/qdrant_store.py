"""Qdrant: vector and BM25 search in one query, fused by the server with Reciprocal Rank Fusion.

``location`` is a server URL, a local directory, or ``:memory:``. A local directory can be open in one process only.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastembed import SparseTextEmbedding
from fastembed.sparse.sparse_embedding_base import SparseEmbedding
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from agentic_rag.core.errors import (
    ConfigurationError,
    IndexIncompatible,
    LimitExceeded,
    VectorStoreError,
    VectorStoreUnavailable,
)
from agentic_rag.core.models import Chunk, DocumentRecord, ScoredChunk
from agentic_rag.core.settings import Settings
from agentic_rag.core.worker_pool import WorkerPool
from agentic_rag.retrieval.chunk_payload import MAX_LISTED_DOCUMENTS, document_record, from_payload, to_payload

__all__ = ["QdrantStore"]

_BATCH = 500
_NAMESPACE = uuid.UUID("6f1c5c2e-4a0b-4b7e-9d53-1d6f0a0f6a11")


class QdrantStore:
    def __init__(self, settings: Settings) -> None:
        location = settings.qdrant_location
        if not location:
            raise ConfigurationError("AGENTIC_RAG_QDRANT_LOCATION is required for the qdrant vector store")
        self._collection = settings.qdrant_collection
        self._candidates = settings.candidate_pool
        self._timeout = settings.store_timeout_seconds
        if location.startswith(("http://", "https://")):
            key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
            self._client = AsyncQdrantClient(url=location, api_key=key, timeout=max(1, round(self._timeout)))
        elif location == ":memory:":
            self._client = AsyncQdrantClient(location=location)
        else:
            self._client = AsyncQdrantClient(path=location)
        self._bm25 = SparseTextEmbedding("Qdrant/bm25")
        self._workers = WorkerPool(1)

    async def ensure_ready(self, *, dimension: int, embedding_model: str) -> None:
        async with self._errors():
            if not await self._client.collection_exists(self._collection):
                await self._client.create_collection(
                    self._collection,
                    vectors_config={"dense": models.VectorParams(size=dimension, distance=models.Distance.COSINE)},
                    sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                )
                return
            vectors = (await self._client.get_collection(self._collection)).config.params.vectors
            dense = vectors.get("dense") if isinstance(vectors, dict) else None
            if dense is None:
                raise IndexIncompatible(
                    "the collection was created by an older version; use a new collection name and ingest again"
                )
            if dense.size != dimension:
                raise IndexIncompatible(details={"index_dimension": dense.size, "requested": dimension})
            points, _ = await self._client.scroll(self._collection, limit=1, with_payload=["metadata"])
        if points:
            indexed_with = _payload(points[0])["metadata"].get("embedding_model")
            if indexed_with != embedding_model:
                raise IndexIncompatible(details={"index_model": indexed_with})

    async def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        texts = [chunk.text for chunk in chunks]
        keywords = await self._workers.run(lambda: list(self._bm25.embed(texts)))
        points = [
            models.PointStruct(
                id=_point_id(chunk.id),
                vector={"dense": list(vector), "bm25": _sparse(keyword)},
                payload=to_payload(chunk),
            )
            for chunk, vector, keyword in zip(chunks, vectors, keywords, strict=True)
        ]
        async with self._errors():
            for start in range(0, len(points), _BATCH):
                await self._client.upsert(self._collection, points[start : start + _BATCH])

    async def delete_document(self, document_id: str, *, keep_chunk_ids: Collection[str] = ()) -> int:
        keep = models.HasIdCondition(has_id=[_point_id(chunk_id) for chunk_id in keep_chunk_ids])
        doomed = models.Filter(must=[_match("document_id", document_id)], must_not=[keep] if keep_chunk_ids else None)
        async with self._errors():
            if not await self._client.collection_exists(self._collection):
                return 0
            count = (await self._client.count(self._collection, count_filter=doomed, exact=True)).count
            if count:
                await self._client.delete(self._collection, points_selector=models.FilterSelector(filter=doomed))
        return count

    async def search(
        self, text: str, vector: Sequence[float], *, limit: int, document_ids: Sequence[str] | None = None
    ) -> list[ScoredChunk]:
        only = None
        if document_ids:
            any_of = models.MatchAny(any=list(document_ids))
            only = models.Filter(must=[models.FieldCondition(key="document_id", match=any_of)])
        keyword = await self._workers.run(lambda: next(iter(self._bm25.query_embed(text))))
        candidates = max(self._candidates, limit)
        async with self._errors():
            if not await self._client.collection_exists(self._collection):
                return []
            result = await self._client.query_points(
                self._collection,
                prefetch=[
                    models.Prefetch(query=list(vector), using="dense", limit=candidates, filter=only),
                    models.Prefetch(query=_sparse(keyword), using="bm25", limit=candidates, filter=only),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        return [ScoredChunk(from_payload(_payload(point)), float(point.score)) for point in result.points]

    async def get_document(self, document_id: str) -> DocumentRecord | None:
        records = await self._records(_match("document_id", document_id), limit=1)
        return records[0] if records else None

    async def list_documents(self, *, offset: int, limit: int) -> list[DocumentRecord]:
        records = await self._records(limit=MAX_LISTED_DOCUMENTS)
        if len(records) == MAX_LISTED_DOCUMENTS:
            raise LimitExceeded("too many documents to list in one collection")
        return sorted(records, key=lambda record: record.id)[offset : offset + limit]

    async def check(self) -> None:
        async with self._errors():
            await self._client.get_collections()

    async def aclose(self) -> None:
        async with asyncio.timeout(5):
            await self._client.close()

    async def _records(self, *conditions: models.FieldCondition, limit: int) -> list[DocumentRecord]:
        first_chunks = models.Filter(must=[_match("chunk_index", 0), *conditions])
        async with self._errors():
            if not await self._client.collection_exists(self._collection):
                return []
            points, _ = await self._client.scroll(
                self._collection, scroll_filter=first_chunks, limit=limit, with_payload=True
            )
        return [document_record(_payload(point)) for point in points]

    @asynccontextmanager
    async def _errors(self) -> AsyncIterator[None]:
        timeout = asyncio.timeout(self._timeout)
        try:
            async with timeout:
                yield
        except (ResponseHandlingException, httpx.TransportError) as exc:
            raise VectorStoreUnavailable() from exc
        except (UnexpectedResponse, ValueError) as exc:
            raise VectorStoreError() from exc
        except TimeoutError as exc:
            if timeout.expired():
                raise VectorStoreUnavailable("the store is not answering") from exc
            raise


def _point_id(chunk_id: str) -> str:
    """Qdrant ids are UUIDs or integers, so the chunk id itself lives in the payload."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def _match(key: str, value: str | int) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _sparse(embedding: SparseEmbedding) -> models.SparseVector:
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def _payload(point: models.Record | models.ScoredPoint) -> dict[str, Any]:
    return point.payload or {}
