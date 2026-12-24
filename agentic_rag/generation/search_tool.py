"""Document search for one question: used by the flow, and by the researcher through a CrewAI tool."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from itertools import zip_longest

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from agentic_rag.core.errors import DeadlineExceeded, DependencyError, RagError
from agentic_rag.core.models import ScoredChunk
from agentic_rag.core.settings import Settings
from agentic_rag.generation.answer_format import fit_to_budget, render_chunks
from agentic_rag.retrieval.retriever import DocumentRetriever

__all__ = ["DocumentSearchTool", "SearchSession"]

_MAX_QUERY_CHARS = 300


class SearchSession:
    """The searches made for one question, and every chunk its agents were shown."""

    def __init__(
        self, retriever: DocumentRetriever, settings: Settings, *, top_k: int, document_ids: Sequence[str] | None
    ) -> None:
        self.seen: dict[str, ScoredChunk] = {}
        self.failure: RagError | None = None
        self._retriever = retriever
        self._top_k = top_k
        self._document_ids = document_ids
        self._max_context_chars = settings.max_context_chars
        self._timeout = settings.crewai_max_seconds
        self._searches_left = settings.crewai_search_budget
        self._loop = asyncio.get_running_loop()

    async def search(self, *queries: str) -> str:
        """Run the queries together and return the passages found, the best of each query first."""
        results = await asyncio.gather(
            *(
                self._retriever.retrieve(query[:_MAX_QUERY_CHARS], top_k=self._top_k, document_ids=self._document_ids)
                for query in queries
            )
        )
        ranked = {hit.chunk.id: hit for rank in zip_longest(*results) for hit in rank if hit is not None}
        shown = fit_to_budget(list(ranked.values()), self._max_context_chars)
        self.seen.update({hit.chunk.id: hit for hit in shown})
        return render_chunks(shown)

    def search_from_worker_thread(self, query: str) -> str:
        """CrewAI runs tools on a worker thread, but the retriever's clients belong to the application's event loop."""
        if self._searches_left == 0:
            return "The search budget is used up. Finish with the evidence you have."
        self._searches_left -= 1
        search = asyncio.run_coroutine_threadsafe(self.search(query), self._loop)
        try:
            return search.result(self._timeout) or "Nothing found. Try different words."
        except Exception as exc:
            # CrewAI shows a tool's error to the model, which would then answer from less evidence than it asked for.
            # Remember the failure so that the request fails instead.
            search.cancel()
            if isinstance(exc, TimeoutError):
                exc = DeadlineExceeded("a search exceeded its time limit")
            self.failure = exc if isinstance(exc, RagError) else DependencyError()
            raise self.failure from exc


class _SearchInput(BaseModel):
    query: str = Field(description="Two to eight distinctive words, different from earlier searches.")


class DocumentSearchTool(BaseTool):
    name: str = "search_documents"
    description: str = (
        "Search the indexed documents by keyword and meaning. Returns passages as <chunk id=...> elements. "
        "Use it when a part of the question is not covered by the evidence you already have."
    )
    args_schema: type[BaseModel] = _SearchInput
    _session: SearchSession = PrivateAttr()

    def __init__(self, session: SearchSession) -> None:
        super().__init__()
        self._session = session

    def _run(self, query: str) -> str:
        return self._session.search_from_worker_thread(query)
 