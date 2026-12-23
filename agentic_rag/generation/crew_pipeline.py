"""The ``crewai`` pipeline: runs an :class:`AnswerFlow` for each question."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

from crewai import BaseLLM

from agentic_rag.core.errors import DeadlineExceeded, ModelFailed, ModelOutputInvalid, RagError
from agentic_rag.core.models import PipelineAnswer
from agentic_rag.core.provider_errors import map_provider_error
from agentic_rag.core.settings import Settings
from agentic_rag.generation.answer_crew import AnswerCrew
from agentic_rag.generation.answer_flow import AnswerFlow
from agentic_rag.generation.answer_format import GroundedAnswer
from agentic_rag.generation.search_tool import SearchSession
from agentic_rag.retrieval.retriever import DocumentRetriever

__all__ = ["CrewPipeline"]

logger = logging.getLogger(__name__)


class CrewPipeline:
    name = "crewai"

    def __init__(self, llm: BaseLLM, retriever: DocumentRetriever, settings: Settings) -> None:
        self._llm = llm
        self._retriever = retriever
        self._settings = settings
        self._slots = asyncio.Semaphore(settings.crewai_max_concurrent)

    async def answer(self, question: str, *, top_k: int, document_ids: Sequence[str] | None = None) -> PipelineAnswer:
        session = SearchSession(self._retriever, self._settings, top_k=top_k, document_ids=document_ids)
        crew = AnswerCrew(self._llm, session, self._settings)
        flow = AnswerFlow(crew, session, max_revisions=self._settings.crewai_max_revisions)
        try:
            async with asyncio.timeout(self._settings.crewai_max_seconds), self._slots:
                answer = await flow.akickoff(inputs={"question": question})
        except TimeoutError as exc:
            raise DeadlineExceeded("the crew did not finish in time") from exc
        except RagError:
            raise
        except Exception as exc:
            if session.failure is not None:
                raise session.failure from exc
            if "guardrail" in str(exc).lower():
                raise ModelOutputInvalid() from exc
            raise map_provider_error(exc, ModelFailed) from exc
        if not isinstance(answer, GroundedAnswer):
            raise ModelOutputInvalid()
        logger.info(
            "crew finished",
            extra={
                "searches": 1 + len(flow.state.queries),
                "facts": len(flow.state.facts),
                "revisions": flow.state.revisions,
            },
        )
        # The sources a reader needs are the chunks behind the verified facts, not everything that was searched.
        proven = {fact.chunk_id for fact in flow.state.facts} | set(answer.citations)
        return PipelineAnswer(
            text=answer.answer,
            cited_chunk_ids=tuple(answer.citations),
            retrieved=tuple(hit for chunk_id, hit in session.seen.items() if chunk_id in proven),
        )
