"""Embeds the query (or takes the vector from the cache), searches the store, and optionally reranks."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from agentic_rag.core.cache import SharedCache, digest
from agentic_rag.core.interfaces import Embedder, VectorStore
from agentic_rag.core.models import ScoredChunk
from agentic_rag.core.settings import Settings
from agentic_rag.retrieval.reranking import FastEmbedReranker

__all__ = ["DocumentRetriever"]


class _Vector(BaseModel):
    values: list[float]


class DocumentRetriever:
    def __init__(
        self,
        settings: Settings,
        *,
        cache: SharedCache,
        embedder: Embedder,
        store: VectorStore,
        reranker: FastEmbedReranker | None,
    ) -> None:
        self._cache = cache
        self._cache_seconds = settings.embedding_cache_seconds
        self._candidates = settings.candidate_pool
        self._embedder = embedder
        self._store = store
        self._reranker = reranker

    async def retrieve(self, query: str, *, top_k: int, document_ids: Sequence[str] | None = None) -> list[ScoredChunk]:
        vector = await self._embed(query)
        limit = max(self._candidates, top_k) if self._reranker else top_k
        hits = await self._store.search(query, vector, limit=limit, document_ids=document_ids)
        if self._reranker and hits:
            return await self._reranker.rerank(query, hits, top_k=top_k)
        return hits

    async def _embed(self, query: str) -> list[float]:
        if not self._cache_seconds:
            return await self._embedder.embed_query(query)
        key = f"embedding:{digest(self._embedder.model_id, query)}"
        cached = await self._cache.get_model(key, _Vector)
        if cached is not None:
            return cached.values
        vector = await self._embedder.embed_query(query)
        await self._cache.set_model(key, _Vector(values=vector), seconds=self._cache_seconds)
        return vector
 