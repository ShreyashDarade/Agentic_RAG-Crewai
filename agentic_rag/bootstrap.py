"""Builds the :class:`RagEngine` the settings describe. Each library is imported only if it is selected."""

from __future__ import annotations

import json

from crewai import BaseLLM

from agentic_rag.core.cache import SharedCache
from agentic_rag.core.errors import ConfigurationError
from agentic_rag.core.interfaces import AnswerPipeline, Embedder, VectorStore
from agentic_rag.core.settings import Settings
from agentic_rag.engine import RagEngine
from agentic_rag.generation.language_model import create_language_model
from agentic_rag.ingestion.document_service import DocumentService
from agentic_rag.ingestion.job_queue import JobQueue
from agentic_rag.retrieval.reranking import FastEmbedReranker
from agentic_rag.retrieval.retriever import DocumentRetriever

__all__ = ["build_engine"]


async def build_engine(settings: Settings) -> RagEngine:
    language_model = create_language_model(settings)
    embedder = _embedder(settings)
    reranker = FastEmbedReranker(model=settings.reranker_model) if settings.use_reranker else None
    store = _vector_store(settings)
    cache = SharedCache(settings)
    retriever = DocumentRetriever(settings, cache=cache, embedder=embedder, store=store, reranker=reranker)
    documents = DocumentService(settings=settings, cache=cache, store=store, embedder=embedder)
    engine = RagEngine(
        settings=settings,
        cache=cache,
        store=store,
        embedder=embedder,
        retriever=retriever,
        documents=documents,
        jobs=JobQueue(settings, cache, documents.ingest_with_deadline),
        pipeline=_pipeline(settings, language_model, retriever),
    )
    try:
        await engine.start()
    except BaseException:
        await engine.aclose()
        raise
    return engine


def _vector_store(settings: Settings) -> VectorStore:
    if settings.vector_store == "qdrant":
        from agentic_rag.retrieval.qdrant_store import QdrantStore

        return QdrantStore(settings)
    from agentic_rag.retrieval.milvus_store import MilvusStore

    return MilvusStore(settings)


def _embedder(settings: Settings) -> Embedder:
    if settings.embedder == "fastembed":
        from agentic_rag.retrieval.embedding import FastEmbedEmbedder

        return FastEmbedEmbedder(model=settings.fastembed_model)
    if settings.embedder == "crewai":
        return _crewai_embedder(settings)
    from agentic_rag.retrieval.embedding import OpenAIEmbedder

    if settings.openai_api_key is None:
        raise ConfigurationError("AGENTIC_RAG_OPENAI_API_KEY is required for the openai embedder")
    return OpenAIEmbedder(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        timeout=settings.openai_timeout_seconds,
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )


def _crewai_embedder(settings: Settings) -> Embedder:
    from agentic_rag.retrieval.embedding import CrewAIEmbedder

    if not settings.crewai_embedder_provider:
        raise ConfigurationError("AGENTIC_RAG_CREWAI_EMBEDDER_PROVIDER is required for the crewai embedder")
    try:
        config = json.loads(settings.crewai_embedder_options)
    except json.JSONDecodeError as exc:
        raise ConfigurationError("AGENTIC_RAG_CREWAI_EMBEDDER_OPTIONS is not valid JSON") from exc
    if not isinstance(config, dict):
        raise ConfigurationError("AGENTIC_RAG_CREWAI_EMBEDDER_OPTIONS must be a JSON object")
    key = settings.crewai_embedder_api_key
    explicit = {
        "model_name": settings.crewai_embedder_model,
        "api_base": settings.crewai_embedder_base_url,
        "api_key": key.get_secret_value() if key else None,
    }
    return CrewAIEmbedder(
        provider=settings.crewai_embedder_provider,
        config={**config, **{name: value for name, value in explicit.items() if value}},
        dimension=settings.embedding_dimension,
    )


def _pipeline(settings: Settings, language_model: BaseLLM, retriever: DocumentRetriever) -> AnswerPipeline:
    if settings.answer_pipeline == "crewai":
        from agentic_rag.generation.crew_pipeline import CrewPipeline

        return CrewPipeline(language_model, retriever, settings)
    from agentic_rag.generation.direct_pipeline import DirectPipeline

    return DirectPipeline(language_model, retriever, max_context_chars=settings.max_context_chars)
 