"""Milvus: vector and BM25 search in one hybrid query, fused by the server with Reciprocal Rank Fusion.

``uri`` is a server (``http://host:19530``) or a local file ending in ``.db``, which runs Milvus Lite in this process.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Collection, Iterable, Sequence
from contextlib import asynccontextmanager
from typing import Any

import grpc
from pymilvus import (
    AnnSearchRequest,
    AsyncMilvusClient,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    RRFRanker,
)
from pymilvus.exceptions import MilvusException

from agentic_rag.core.errors import (
    ConfigurationError,
    IndexIncompatible,
    LimitExceeded,
    ValidationFailed,
    VectorStoreError,
    VectorStoreUnavailable,
)
from agentic_rag.core.models import Chunk, DocumentRecord, ScoredChunk
from agentic_rag.core.settings import Settings
from agentic_rag.retrieval.chunk_payload import MAX_LISTED_DOCUMENTS, document_record, from_payload, to_payload

__all__ = ["MilvusStore"]

_FIELDS = ["chunk_id", "document_id", "chunk_index", "page", "text", "document_name", "metadata"]
_UPSERT_BATCH = 500  # keeps a message well below Milvus's 64 MB limit
_CONNECT_FAILED = 2  # MilvusException.code
_IDENTIFIER = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
# Milvus Lite accepts this but does not stem; a Milvus server does.
_ANALYZER = {"tokenizer": "standard", "filter": ["lowercase", {"type": "stemmer", "language": "english"}]}


class MilvusStore:
    def __init__(self, settings: Settings) -> None:
        if not settings.milvus_uri:
            raise ConfigurationError("AGENTIC_RAG_MILVUS_URI is required for the milvus vector store")
        self._settings = settings
        self._collection = settings.milvus_collection
        self._timeout = settings.store_timeout_seconds
        self._connection: dict[str, Any] = {
            "uri": settings.milvus_uri,
            "token": settings.milvus_token.get_secret_value() if settings.milvus_token else "",
            "timeout": self._timeout,
        }
        self._client: AsyncMilvusClient | None = None
        self._loaded = False
        self._opening = asyncio.Lock()
        # Milvus Lite needs writes to one collection to be serialised; a server does not.
        is_server = settings.milvus_uri.startswith(("http://", "https://"))
        self._writing = asyncio.Semaphore(64 if is_server else 1)

    async def ensure_ready(self, *, dimension: int, embedding_model: str) -> None:
        async with self._call() as client:
            if not await self._is_loaded(client):
                async with self._opening:
                    if not await self._is_loaded(client):
                        await asyncio.to_thread(self._create_collection, dimension)
                        await self._is_loaded(client)
                return
            description = await client.describe_collection(self._collection)
            fields = {field["name"]: field for field in description["fields"]}
            if not {"dense", "sparse", "chunk_id"} <= fields.keys():
                raise IndexIncompatible(
                    "the collection was created by an older version; use a new collection name and ingest again"
                )
            actual = int(fields["dense"]["params"]["dim"])
            if actual != dimension:
                raise IndexIncompatible(details={"index_dimension": actual, "requested": dimension})
            rows = await client.query(self._collection, filter="chunk_index >= 0", output_fields=["metadata"], limit=1)
            if rows and rows[0]["metadata"].get("embedding_model") != embedding_model:
                raise IndexIncompatible(details={"index_model": rows[0]["metadata"].get("embedding_model")})

    async def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        rows = [{**to_payload(chunk), "dense": list(vector)} for chunk, vector in zip(chunks, vectors, strict=True)]
        async with self._writing, self._call() as client:
            for start in range(0, len(rows), _UPSERT_BATCH):
                await client.upsert(self._collection, rows[start : start + _UPSERT_BATCH])

    async def delete_document(self, document_id: str, *, keep_chunk_ids: Collection[str] = ()) -> int:
        expression = f"document_id in {_literal([document_id])}"
        if keep_chunk_ids:
            expression += f" and chunk_id not in {_literal(sorted(keep_chunk_ids))}"
        async with self._writing, self._call() as client:
            if not await self._is_loaded(client):
                return 0
            result = await client.delete(self._collection, filter=expression)
        return len(result) if isinstance(result, list) else int(result.get("delete_count", 0))

    async def search(
        self, text: str, vector: Sequence[float], *, limit: int, document_ids: Sequence[str] | None = None
    ) -> list[ScoredChunk]:
        expression = f"document_id in {_literal(document_ids)}" if document_ids else ""
        candidates = max(self._settings.candidate_pool, limit)
        semantic = AnnSearchRequest(
            data=[list(vector)],
            anns_field="dense",
            param={"metric_type": "COSINE", "params": {"ef": max(self._settings.search_ef, candidates)}},
            limit=candidates,
            expr=expression,
        )
        keyword = AnnSearchRequest(
            data=[text], anns_field="sparse", param={"metric_type": "BM25"}, limit=candidates, expr=expression
        )
        async with self._call() as client:
            if not await self._is_loaded(client):
                return []
            result = await client.hybrid_search(
                self._collection,
                [semantic, keyword],
                ranker=RRFRanker(self._settings.rrf_k),
                limit=limit,
                output_fields=_FIELDS,
            )
        return [ScoredChunk(from_payload(hit["entity"]), float(hit["distance"])) for hit in result[0]]

    async def get_document(self, document_id: str) -> DocumentRecord | None:
        records = await self._records(f"document_id in {_literal([document_id])} and chunk_index == 0", limit=1)
        return records[0] if records else None

    async def list_documents(self, *, offset: int, limit: int) -> list[DocumentRecord]:
        records = await self._records("chunk_index == 0", limit=MAX_LISTED_DOCUMENTS)
        if len(records) == MAX_LISTED_DOCUMENTS:
            raise LimitExceeded("too many documents to list in one collection")
        return sorted(records, key=lambda record: record.id)[offset : offset + limit]

    async def check(self) -> None:
        async with self._call() as client:
            await client.list_collections()

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            async with asyncio.timeout(5):
                await client.close()

    async def _records(self, expression: str, *, limit: int) -> list[DocumentRecord]:
        async with self._call() as client:
            if not await self._is_loaded(client):
                return []
            rows = await client.query(self._collection, filter=expression, output_fields=_FIELDS, limit=limit)
        return [document_record(row) for row in rows]

    async def _is_loaded(self, client: AsyncMilvusClient) -> bool:
        """Whether the collection exists. Its first use after a start also loads it, which Milvus Lite requires."""
        if not self._loaded and await client.has_collection(self._collection):
            await client.load_collection(self._collection)
            self._loaded = True
        return self._loaded

    def _create_collection(self, dimension: int) -> None:
        """Uses the blocking client: Milvus Lite does not implement the call the async one makes after indexing."""
        schema = MilvusClient.create_schema(auto_id=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("document_id", DataType.VARCHAR, max_length=128)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("page", DataType.INT64)
        schema.add_field("text", DataType.VARCHAR, max_length=65535, enable_analyzer=True, analyzer_params=_ANALYZER)
        schema.add_field("document_name", DataType.VARCHAR, max_length=1024)
        schema.add_field("metadata", DataType.JSON)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=dimension)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(
            Function(
                name="bm25",
                function_type=FunctionType.BM25,
                input_field_names=["text"],
                output_field_names=["sparse"],
            )
        )
        indexes = MilvusClient.prepare_index_params()
        indexes.add_index(
            field_name="dense",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": self._settings.hnsw_m, "efConstruction": self._settings.hnsw_ef_construction},
        )
        indexes.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        client = MilvusClient(**self._connection)
        try:
            client.create_collection(
                self._collection,
                schema=schema,
                index_params=indexes,
                consistency_level=self._settings.consistency_level,
            )
        finally:
            client.close()

    @asynccontextmanager
    async def _call(self) -> AsyncIterator[AsyncMilvusClient]:
        timeout = asyncio.timeout(self._timeout)
        try:
            async with timeout:
                if self._client is None:
                    self._client = AsyncMilvusClient(**self._connection)
                yield self._client
        except MilvusException as exc:
            self._loaded = False  # the collection may have been dropped or released
            raise (VectorStoreUnavailable if exc.code == _CONNECT_FAILED else VectorStoreError)() from exc
        except grpc.RpcError as exc:
            self._loaded = False
            raise VectorStoreUnavailable() from exc
        except TimeoutError as exc:
            if timeout.expired():
                raise VectorStoreUnavailable("the store is not answering") from exc
            raise


def _literal(identifiers: Iterable[str]) -> str:
    """A Milvus list literal. The allowed characters cannot end a string, so a value cannot change the expression.
    (Milvus Lite does not support ``filter_params``.)"""
    values = list(identifiers)
    if not all(_IDENTIFIER.fullmatch(value) for value in values):
        raise ValidationFailed("an identifier contains characters that are not allowed")
    return "[" + ", ".join(f'"{value}"' for value in values) + "]"
 