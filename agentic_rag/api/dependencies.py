"""What route functions ask for."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from agentic_rag.core.errors import ConfigurationError
from agentic_rag.engine import RagEngine

__all__ = ["EngineDep"]


def _engine(request: Request) -> RagEngine:
    engine: RagEngine | None = request.app.state.engine
    if engine is None:
        raise ConfigurationError("the engine is not initialised")
    return engine


EngineDep = Annotated[RagEngine, Depends(_engine)]
