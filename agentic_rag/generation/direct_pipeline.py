"""The ``direct`` pipeline: retrieve once, then ask the model once for a structured answer."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files

from crewai import BaseLLM
from pydantic import ValidationError

from agentic_rag.core.errors import ModelFailed, ModelOutputInvalid
from agentic_rag.core.models import PipelineAnswer
from agentic_rag.core.provider_errors import map_provider_error
from agentic_rag.generation.answer_format import NOT_FOUND, GroundedAnswer, fit_to_budget, render_chunks
from agentic_rag.retrieval.retriever import DocumentRetriever

__all__ = ["DirectPipeline"]

_INSTRUCTIONS = files("agentic_rag.prompts").joinpath("direct_answer.md").read_text(encoding="utf-8")


class DirectPipeline:
    name = "direct"

    def __init__(self, llm: BaseLLM, retriever: DocumentRetriever, *, max_context_chars: int) -> None:
        self._retriever = retriever
        self._llm = llm
        self._max_context_chars = max_context_chars

    async def answer(self, question: str, *, top_k: int, document_ids: Sequence[str] | None = None) -> PipelineAnswer:
        hits = await self._retriever.retrieve(question, top_k=top_k, document_ids=document_ids)
        if not hits:
            return PipelineAnswer(text=NOT_FOUND, cited_chunk_ids=(), retrieved=())
        shown = fit_to_budget(hits, self._max_context_chars)
        prompt = f"<context>\n{render_chunks(shown)}\n</context>\n\nQuestion: {question}"
        try:
            reply = await self._llm.acall(
                [{"role": "system", "content": _INSTRUCTIONS}, {"role": "user", "content": prompt}],
                response_model=GroundedAnswer,
            )
            if isinstance(reply, str):  # a provider without native structured output
                reply = GroundedAnswer.model_validate_json(reply)
        except ValidationError as exc:
            raise ModelOutputInvalid() from exc
        except Exception as exc:
            raise map_provider_error(exc, ModelFailed) from exc
        if not isinstance(reply, GroundedAnswer):
            raise ModelOutputInvalid()
        return PipelineAnswer(text=reply.answer, cited_chunk_ids=tuple(reply.citations), retrieved=tuple(shown))
