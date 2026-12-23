"""Cross-encoder reranking with FastEmbed (ONNX, runs locally on the CPU)."""

from __future__ import annotations

from collections.abc import Sequence

from fastembed.rerank.cross_encoder import TextCrossEncoder

from agentic_rag.core.models import ScoredChunk
from agentic_rag.core.worker_pool import WorkerPool

__all__ = ["FastEmbedReranker"]


class FastEmbedReranker:
    """Scores are the model's raw logits: higher is better, and they are not comparable with search scores."""

    def __init__(self, *, model: str) -> None:
        self._encoder = TextCrossEncoder(model)
        self._workers = WorkerPool(1)

    async def rerank(self, query: str, candidates: Sequence[ScoredChunk], *, top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        texts = [hit.chunk.text for hit in candidates]
        scores = await self._workers.run(lambda: list(self._encoder.rerank(query, texts)))
        ranked = [ScoredChunk(hit.chunk, float(score)) for hit, score in zip(candidates, scores, strict=True)]
        return sorted(ranked, key=lambda hit: -hit.score)[:top_k]
