"""Text embedding: a local FastEmbed model, the OpenAI API, or any provider CrewAI supports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import openai

from agentic_rag.core.errors import ConfigurationError, EmbeddingFailed, RagError
from agentic_rag.core.provider_errors import map_provider_error
from agentic_rag.core.worker_pool import WorkerPool

__all__ = ["CrewAIEmbedder", "FastEmbedEmbedder", "OpenAIEmbedder"]


class OpenAIEmbedder:
    """The OpenAI API, or a server that speaks it when ``base_url`` is set."""

    def __init__(self, *, api_key: str, base_url: str | None, timeout: float, model: str, dimension: int) -> None:
        self._client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=1)
        self._model = model
        self.dimension = dimension
        self.model_id = f"openai:{model}:{dimension}"

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = await self._client.embeddings.create(
                model=self._model, input=list(texts), dimensions=self.dimension
            )
        except openai.OpenAIError as exc:
            raise map_provider_error(exc, EmbeddingFailed) from exc
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    async def embed_query(self, text: str) -> list[float]:
        return _single(await self.embed_documents([text]))

    async def aclose(self) -> None:
        await self._client.close()


class FastEmbedEmbedder:
    """A local ONNX model. The first start downloads it from Hugging Face; after that nothing leaves the machine."""

    def __init__(self, *, model: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model)
        self.dimension = len(next(iter(self._model.embed(["dimension"]))))
        self.model_id = f"fastembed:{model}:{self.dimension}"
        self._workers = WorkerPool(1)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._workers.run(lambda: [vector.tolist() for vector in self._model.embed(list(texts))])

    async def embed_query(self, text: str) -> list[float]:
        # query_embed adds the instruction some models expect in front of a query
        return await self._workers.run(lambda: next(iter(self._model.query_embed(text))).tolist())

    async def aclose(self) -> None:
        return None


class CrewAIEmbedder:
    """Any provider of CrewAI's embedding factory (Azure, Bedrock, Cohere, Google, Ollama, Voyage, ...)."""

    def __init__(self, *, provider: str, config: dict[str, Any], dimension: int) -> None:
        from crewai.rag.embeddings.factory import build_embedder

        try:
            self._embed: Any = build_embedder({"provider": provider, "config": config})
        except Exception as exc:
            raise ConfigurationError(f"the CrewAI embedder {provider!r} could not be configured") from exc
        self.dimension = dimension
        self.model_id = f"crewai:{provider}:{config.get('model_name', 'default')}:{dimension}"
        self._workers = WorkerPool(8)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = await self._workers.run(self._embed, list(texts))
        except RagError:
            raise
        except Exception as exc:
            raise map_provider_error(exc, EmbeddingFailed) from exc
        return [[float(value) for value in vector] for vector in vectors]

    async def embed_query(self, text: str) -> list[float]:
        vector = _single(await self.embed_documents([text]))
        if len(vector) != self.dimension:
            raise EmbeddingFailed("the provider returned a vector of an unexpected size")
        return vector

    async def aclose(self) -> None:
        return None


def _single(vectors: list[list[float]]) -> list[float]:
    if len(vectors) != 1:
        raise EmbeddingFailed("the provider returned the wrong number of embeddings")
    return vectors[0]
 