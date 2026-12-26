"""The engine: every operation the HTTP API and the in-process client offer, each with a deadline."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from agentic_rag.core.cache import SharedCache, digest
from agentic_rag.core.errors import (
    DeadlineExceeded,
    IndexIncompatible,
    LimitExceeded,
    ModelOutputInvalid,
    RagError,
    ValidationFailed,
)
from agentic_rag.core.interfaces import AnswerPipeline, Embedder, VectorStore
from agentic_rag.core.models import ScoredChunk
from agentic_rag.core.schemas import (
    DeleteResult,
    DocumentInfo,
    DocumentList,
    Job,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
    Source,
)
from agentic_rag.core.settings import Settings
from agentic_rag.ingestion.document_service import DocumentService
from agentic_rag.ingestion.job_queue import JobQueue
from agentic_rag.retrieval.retriever import DocumentRetriever

__all__ = ["RagEngine"]

logger = logging.getLogger(__name__)

_SNIPPET_CHARS = 300


class RagEngine:
    def __init__(
        self,
        *,
        settings: Settings,
        cache: SharedCache,
        store: VectorStore,
        embedder: Embedder,
        retriever: DocumentRetriever,
        documents: DocumentService,
        jobs: JobQueue,
        pipeline: AnswerPipeline,
    ) -> None:
        self._settings = settings
        self._cache = cache
        self._store = store
        self._embedder = embedder
        self._retriever = retriever
        self._documents = documents
        self.jobs = jobs
        self._pipeline = pipeline
        self._answer_recipe = "|".join(
            (pipeline.name, settings.openai_chat_model, settings.crewai_llm_model or "", str(settings.use_reranker))
        )
        self._index_checked = False

    async def start(self) -> None:
        # CrewAI makes its model calls on the event loop's default threads, of which there are few on a small machine.
        threads = ThreadPoolExecutor(self._settings.crewai_max_concurrent * 2, thread_name_prefix="crew")
        asyncio.get_running_loop().set_default_executor(threads)
        await self.jobs.start()

    async def query(self, request: QueryRequest) -> QueryResponse:
        question, top_k = self._text(request.question), self._top_k(request.top_k)
        async with self._deadline():
            await self._check_index_once()
            if not self._settings.answer_cache_seconds:
                return await self._answer(question, top_k, request.document_ids)
            # The index version is read first: an answer computed while the index changes is stored under the old one.
            version = await self._cache.index_version()
            scope = ",".join(sorted(request.document_ids or []))
            key = f"answer:{version}:{digest(self._answer_recipe, question, str(top_k), scope)}"
            cached = await self._cache.get_model(key, QueryResponse)
            if cached is not None:
                return cached
            response = await self._answer(question, top_k, request.document_ids)
            await self._cache.set_model(key, response, seconds=self._settings.answer_cache_seconds)
            return response

    async def _answer(self, question: str, top_k: int, document_ids: list[str] | None) -> QueryResponse:
        result = await self._pipeline.answer(question, top_k=top_k, document_ids=document_ids)
        citations = list(dict.fromkeys(result.cited_chunk_ids))
        unknown = set(citations) - {hit.chunk.id for hit in result.retrieved}
        if unknown:
            raise ModelOutputInvalid(
                "the answer cited chunks that were not retrieved", details={"unknown_citation_count": len(unknown)}
            )
        return QueryResponse(
            answer=result.text,
            grounded=bool(citations),
            citations=citations,
            sources=[_source(hit) for hit in result.retrieved],
            pipeline=self._pipeline.name,
        )

    async def search(self, request: SearchRequest) -> SearchResponse:
        query = self._text(request.query)
        async with self._deadline():
            await self._check_index_once()
            hits = await self._retriever.retrieve(
                query, top_k=self._top_k(request.top_k), document_ids=request.document_ids
            )
        return SearchResponse(hits=[_search_hit(hit) for hit in hits])

    async def submit_document(self, name: str, data: bytes) -> Job:
        """Queue a file for indexing. A file that can never be indexed is refused here."""
        name = self._documents.check_upload(name, data)
        async with self._deadline():
            return await self.jobs.submit(name, data)

    async def get_job(self, job_id: str) -> Job:
        async with self._deadline():
            return await self.jobs.get(job_id)

    async def list_documents(self, *, limit: int = 50, page_token: str | None = None) -> DocumentList:
        async with self._deadline():
            return await self._documents.list_page(limit=limit, page_token=page_token)

    async def get_document(self, document_id: str) -> DocumentInfo:
        async with self._deadline():
            return await self._documents.get(document_id)

    async def delete_document(self, document_id: str) -> DeleteResult:
        async with self._deadline():
            return await self._documents.delete(document_id)

    async def ready(self) -> ReadyResponse:
        probes = {"vector_store": self._store.check(), "index": self._check_index(), "queue": self._cache.check()}
        states = await asyncio.gather(*(self._probe(probe) for probe in probes.values()))
        checks = dict(zip(probes, states, strict=True))
        # Without the queue uploads are refused but questions are still answered, so the server stays in service.
        return ReadyResponse(ready=checks["vector_store"] == checks["index"] == "ok", checks=checks)

    async def aclose(self) -> None:
        for resource in (self.jobs, self._store, self._embedder, self._cache):
            try:
                await resource.aclose()
            except Exception:
                logger.exception("error while closing a resource")

    async def _probe(self, check: Awaitable[None]) -> str:
        try:
            async with asyncio.timeout(self._settings.health_check_timeout_seconds):
                await check
        except TimeoutError:
            return "timeout"
        except IndexIncompatible:
            return "incompatible"
        except RagError:
            return "unavailable"
        return "ok"

    async def _check_index(self) -> None:
        """The index must have been built by the configured embedding model."""
        self._index_checked = False
        await self._store.ensure_ready(dimension=self._embedder.dimension, embedding_model=self._embedder.model_id)
        self._index_checked = True

    async def _check_index_once(self) -> None:
        if not self._index_checked:
            await self._check_index()

    def _text(self, text: str) -> str:
        text = text.strip()
        if not text:
            raise ValidationFailed("the question is empty")
        if len(text) > self._settings.max_question_chars:
            raise LimitExceeded(details={"max_question_chars": self._settings.max_question_chars})
        return text

    def _top_k(self, requested: int | None) -> int:
        top_k = requested or self._settings.default_top_k
        if top_k > self._settings.max_top_k:
            raise LimitExceeded(details={"max_top_k": self._settings.max_top_k})
        return top_k

    @asynccontextmanager
    async def _deadline(self) -> AsyncIterator[None]:
        timeout = asyncio.timeout(self._settings.request_deadline_seconds)
        try:
            async with timeout:
                yield
        except TimeoutError as exc:
            if timeout.expired():
                raise DeadlineExceeded() from exc
            raise


def _source(hit: ScoredChunk) -> Source:
    return Source(
        chunk_id=hit.chunk.id,
        document_id=hit.chunk.document_id,
        document_name=hit.chunk.document_name,
        snippet=hit.chunk.text[:_SNIPPET_CHARS],
        score=hit.score,
        page=hit.chunk.page,
    )


def _search_hit(hit: ScoredChunk) -> SearchHit:
    return SearchHit(
        chunk_id=hit.chunk.id,
        document_id=hit.chunk.document_id,
        document_name=hit.chunk.document_name,
        text=hit.chunk.text,
        score=hit.score,
        page=hit.chunk.page,
    )
 