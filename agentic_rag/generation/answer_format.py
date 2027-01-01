"""What the models are asked to return, and how retrieved text is shown to them."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from typing import TypeVar

from crewai import TaskOutput
from crewai.lite_agent_output import LiteAgentOutput
from pydantic import BaseModel, Field, ValidationError

from agentic_rag.core.models import ScoredChunk

__all__ = [
    "NOT_FOUND",
    "NOT_VERIFIED",
    "Evidence",
    "Fact",
    "GroundedAnswer",
    "Review",
    "SearchPlan",
    "contains_quote",
    "fit_to_budget",
    "parse_output",
    "render_chunks",
]

NOT_FOUND = "I could not find information about that in the indexed documents."
NOT_VERIFIED = "The indexed documents mention this, but I could not write an answer that they fully support."

_NOT_A_WORD = re.compile(r"\W+")
_ELLIPSIS = re.compile(r"\.{3}|\u2026")

M = TypeVar("M", bound=BaseModel)


class SearchPlan(BaseModel):
    queries: list[str] = Field(description="One to four short search queries.")


class Fact(BaseModel):
    statement: str = Field(description="The fact in one self-contained sentence.")
    quote: str = Field(description="The words that prove it, copied exactly from one chunk.")
    chunk_id: str = Field(description="The id of that chunk.")


class Evidence(BaseModel):
    facts: list[Fact] = Field(description="Every relevant fact; empty if the documents hold none.")
    sufficient: bool = Field(description="Whether the facts answer the whole question.")
    missing: str = Field(description="What the documents do not say; empty if nothing is missing.")


class GroundedAnswer(BaseModel):
    answer: str = Field(description="The answer, without chunk ids in the text.")
    found: bool = Field(description="False if the documents answer no part of the question, true otherwise.")
    citations: list[str] = Field(description="The id of every chunk the answer relies on; empty if none.")

    @property
    def sources(self) -> tuple[str, ...]:
        """The citations, unless nothing was found: models then tend to cite what they read in vain."""
        return tuple(self.citations) if self.found else ()


class Review(BaseModel):
    unsupported_claims: list[str] = Field(
        description="Each claim that no fact supports or that a fact contradicts, with what the facts say; or empty."
    )
    omissions: list[str] = Field(
        description="Each part of the question that the facts answer but the draft does not; empty if none."
    )


def render_chunks(hits: Sequence[ScoredChunk]) -> str:
    """Retrieved text is untrusted, so it is escaped: a chunk cannot close its own element or forge another."""
    return "\n".join(
        f'<chunk id="{hit.chunk.id}" source="{html.escape(hit.chunk.document_name)}"'
        + (f' page="{hit.chunk.page}"' if hit.chunk.page else "")
        + f">\n{html.escape(hit.chunk.text, quote=False)}\n</chunk>"
        for hit in hits
    )


def fit_to_budget(hits: Sequence[ScoredChunk], max_chars: int) -> list[ScoredChunk]:
    """The best hits that fit in ``max_chars``; always at least the first."""
    kept: list[ScoredChunk] = []
    total = 0
    for hit in hits:
        total += len(hit.chunk.text)
        if kept and total > max_chars:
            break
        kept.append(hit)
    return kept


def contains_quote(text: str, quote: str) -> bool:
    """Whether ``quote`` is in ``text``, ignoring case, spacing and punctuation (line breaks in a PDF, for example). The
    parts of a quote shortened with "..." must all be there, in order."""
    parts = [letters for part in _ELLIPSIS.split(quote) if (letters := _letters(part))]
    source = _letters(text)
    position = 0
    for part in parts:
        found = source.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    return bool(parts)


def parse_output[M: BaseModel](output: TaskOutput | LiteAgentOutput, model: type[M]) -> M | None:
    """The structured result of a task. After a tool call CrewAI passes a guardrail the JSON text, not the object."""
    if isinstance(output.pydantic, model):
        return output.pydantic
    try:
        return model.model_validate_json(output.raw[output.raw.find("{") : output.raw.rfind("}") + 1])
    except ValidationError:
        return None


def _letters(text: str) -> str:
    return _NOT_A_WORD.sub("", html.unescape(text).lower())
 