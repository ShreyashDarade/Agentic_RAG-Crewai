"""Builds the FastAPI application."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Any

from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.body_limit import RequestBodyLimitMiddleware

from agentic_rag.api.errors import install_error_handlers
from agentic_rag.api.metrics import Metrics
from agentic_rag.api.middleware import (
    AccessLogMiddleware,
    ApiKeyMiddleware,
    LoadSheddingMiddleware,
    UploadSizeMiddleware,
)
from agentic_rag.api.routes import operations, v1
from agentic_rag.bootstrap import build_engine
from agentic_rag.core.errors import ConfigurationError
from agentic_rag.core.schemas import ProblemDetails
from agentic_rag.core.settings import Settings

__all__ = ["create_app"]

_MULTIPART_OVERHEAD = 64 * 1024  # the engine checks the exact file size
_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
_PROBLEMS: dict[int | str, dict[str, Any]] = {
    status: {"model": ProblemDetails, "description": description}
    for status, description in {
        401: "Missing or invalid API key",
        422: "Invalid request or limit exceeded",
        502: "A dependency failed",
        503: "Overloaded, or a dependency is unavailable",
        504: "Deadline exceeded",
    }.items()
}


def create_app(settings: Settings) -> FastAPI:
    if not settings.api_keys and not settings.allow_unauthenticated:
        raise ConfigurationError("AGENTIC_RAG_API_KEYS is required (or set AGENTIC_RAG_ALLOW_UNAUTHENTICATED)")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = await build_engine(settings)
        try:
            yield
        finally:
            app.state.draining = True
            await app.state.engine.aclose()

    max_body = settings.max_upload_bytes + _MULTIPART_OVERHEAD
    app = FastAPI(
        title="Agentic RAG",
        version=version("agentic-rag"),
        description="Retrieval-augmented question answering over your documents.",
        lifespan=lifespan,
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.engine = None
    app.state.draining = False
    app.state.metrics = metrics = Metrics()
    install_error_handlers(app, metrics)

    app.include_router(v1, responses=_PROBLEMS)
    app.include_router(operations)

    # The last one added runs first: request id, access log, metrics, API key, load shedding, size, CORS.
    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allow_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        )
    app.add_middleware(RequestBodyLimitMiddleware, max_body_size=max_body)
    app.add_middleware(UploadSizeMiddleware, max_bytes=max_body, metrics=metrics)
    app.add_middleware(LoadSheddingMiddleware, limit=settings.max_inflight_requests, metrics=metrics)
    app.add_middleware(ApiKeyMiddleware, settings=settings, metrics=metrics)
    metrics.instrument(app)
    app.add_middleware(AccessLogMiddleware, metrics=metrics)
    app.add_middleware(CorrelationIdMiddleware, validator=lambda value: _REQUEST_ID.fullmatch(value) is not None)
    return app
