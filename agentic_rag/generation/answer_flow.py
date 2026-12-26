"""How a question becomes an answer, as a CrewAI Flow.

1. Search with the question itself. Nothing found: say so, without asking a model.
2. The planner writes more queries; all of them are searched at once.
3. The researcher extracts facts with quotes. Only facts whose quote is really in the document are kept; none: say so.
4. The writer answers from those facts and the reviewer checks the draft. A draft with an unsupported claim or an
   omission goes back to the writer. If a claim is still unsupported after the last revision, no answer is given.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from crewai import Crew, CrewOutput
from crewai.flow import Flow, listen, or_, router, start
from pydantic import BaseModel, PrivateAttr

from agentic_rag.core.errors import ModelOutputInvalid
from agentic_rag.generation.answer_crew import AnswerCrew
from agentic_rag.generation.answer_format import (
    NOT_FOUND,
    NOT_VERIFIED,
    Evidence,
    Fact,
    GroundedAnswer,
    Review,
    SearchPlan,
)
from agentic_rag.generation.search_tool import SearchSession

__all__ = ["AnswerFlow"]

M = TypeVar("M", bound=BaseModel)

_MAX_QUERIES = 4
_PREVIEW_CHARS = 2000


class AnswerState(BaseModel):
    question: str = ""
    preview: str = ""
    queries: list[str] = []
    passages: str = ""
    facts: list[Fact] = []
    missing: str = ""
    answer: GroundedAnswer | None = None
    review: Review | None = None
    revisions: int = 0


class AnswerFlow(Flow[AnswerState]):
    _skip_auto_memory: bool = True  # a request must not remember another user's question
    _crew: AnswerCrew = PrivateAttr()
    _session: SearchSession = PrivateAttr()
    _max_revisions: int = PrivateAttr()

    def __init__(self, crew: AnswerCrew, session: SearchSession, *, max_revisions: int) -> None:
        super().__init__(suppress_flow_events=True, tracing=False)
        self._crew = crew
        self._session = session
        self._max_revisions = max_revisions

    @start()
    async def search_question(self) -> None:
        self.state.preview = await self._session.search(self.state.question)

    @router(search_question)
    def route_first_search(self) -> str:
        return "found" if self._session.seen else "nothing_found"

    @listen("found")
    async def plan(self) -> None:
        plan = await self._run(self._crew.planning(), SearchPlan, preview=self.state.preview[:_PREVIEW_CHARS])
        self.state.queries = [query for query in plan.queries if query.strip()][:_MAX_QUERIES]

    @listen(plan)
    async def search_plan(self) -> None:
        self.state.passages = await self._session.search(self.state.question, *self.state.queries)

    @listen(search_plan)
    async def research(self) -> None:
        evidence = await self._run(
            self._crew.research(), Evidence, queries=json.dumps(self.state.queries), evidence=self.state.passages
        )
        self.state.facts = [fact for fact in evidence.facts if self._crew.is_proven(fact)]
        self.state.missing = evidence.missing or "nothing"

    @router(research)
    def route_evidence(self) -> str:
        return "proven" if self.state.facts else "nothing_found"

    @listen(or_("proven", "rejected"))
    async def write(self) -> None:
        facts = json.dumps([fact.model_dump() for fact in self.state.facts], indent=1, ensure_ascii=False)
        output = await self._kickoff(
            self._crew.writing(), facts=facts, missing=self.state.missing, feedback=self._feedback()
        )
        self.state.answer = _parsed(output.tasks_output[0].pydantic, GroundedAnswer)
        self.state.review = _parsed(output.tasks_output[1].pydantic, Review)

    @router(write)
    def route_review(self) -> str:
        review = _parsed(self.state.review, Review)
        if (review.unsupported_claims or review.omissions) and self.state.revisions < self._max_revisions:
            self.state.revisions += 1
            return "rejected"
        # A correct answer that could say more is still worth giving; one with an unsupported claim is not.
        return "not_verified" if review.unsupported_claims else "approved"

    @listen("approved")
    def finish(self) -> GroundedAnswer:
        return _parsed(self.state.answer, GroundedAnswer)

    @listen("nothing_found")
    def report_nothing_found(self) -> GroundedAnswer:
        return GroundedAnswer(answer=NOT_FOUND, found=False, citations=[])

    @listen("not_verified")
    def report_not_verified(self) -> GroundedAnswer:
        return GroundedAnswer(answer=NOT_VERIFIED, found=False, citations=[])

    def _feedback(self) -> str:
        if not self.state.review or not self.state.answer:
            return "This is the first draft."
        review = self.state.review
        problems = [f"- Not supported by the facts: {claim}" for claim in review.unsupported_claims]
        problems += [f"- Missing, although the facts answer it: {omission}" for omission in review.omissions]
        return (
            f"Your previous draft was rejected.\n<draft>\n{self.state.answer.answer}\n</draft>\n"
            "Fix these problems and keep what was right:\n" + "\n".join(problems)
        )

    async def _run(self, crew: Crew, model: type[M], **inputs: str) -> M:
        return _parsed((await self._kickoff(crew, **inputs)).pydantic, model)

    async def _kickoff(self, crew: Crew, **inputs: str) -> CrewOutput:
        output = await crew.akickoff(inputs={"question": self.state.question, **inputs})
        if self._session.failure is not None:
            raise self._session.failure
        return _parsed(output, CrewOutput)


def _parsed[M: BaseModel](value: Any, model: type[M]) -> M:
    if not isinstance(value, model):
        raise ModelOutputInvalid()
    return value
 