"""ASGI middleware for what has to happen before FastAPI reads a request body."""

from __future__ import annotations

import logging
import random
import time

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agentic_rag.api.errors import problem_response
from agentic_rag.api.metrics import Metrics
from agentic_rag.api.security import is_authorized
from agentic_rag.core.errors import AuthenticationFailed, Overloaded, PayloadTooLarge, RagError
from agentic_rag.core.settings import Settings

__all__ = ["AccessLogMiddleware", "ApiKeyMiddleware", "LoadSheddingMiddleware", "UploadSizeMiddleware"]

logger = logging.getLogger("agentic_rag.access")


def _path(scope: Scope) -> str:
    """The path below ``--root-path``, which some servers leave in ``scope["path"]``."""
    path: str = scope["path"]
    root: str = scope.get("root_path", "")
    return path[len(root) :] if root and path.startswith(f"{root}/") else path


def _is_api(scope: Scope) -> bool:
    return scope["type"] == "http" and f"{_path(scope)}/".startswith("/v1/")


class AccessLogMiddleware:
    """One log line per request, and the last-resort 500 response."""

    def __init__(self, app: ASGIApp, *, metrics: Metrics) -> None:
        self._app = app
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        status = 0
        began = time.perf_counter()

        async def watch(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self._app(scope, receive, watch)
        except Exception:
            logger.exception("unhandled error")
            if not status:
                await problem_response(RagError(), self._metrics)(scope, receive, watch)
        finally:
            logger.info(
                "request",
                extra={
                    "method": scope["method"],
                    "route": getattr(scope.get("route"), "path", "unmatched"),  # the template, never the raw path
                    "status": status,
                    "duration_ms": round((time.perf_counter() - began) * 1000, 2),
                },
            )


class ApiKeyMiddleware:
    """Refuses an anonymous caller before the body is read or the request counts as work in progress."""

    def __init__(self, app: ASGIApp, *, settings: Settings, metrics: Metrics) -> None:
        self._app = app
        self._settings = settings
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        protected = _is_api(scope) or (scope["type"] == "http" and _path(scope) == "/metrics")
        authorized = not protected or is_authorized(self._settings, Headers(scope=scope).get("authorization"))
        # A CORS preflight (OPTIONS) carries no credentials by design.
        if not authorized and scope["method"] != "OPTIONS":
            await problem_response(AuthenticationFailed(), self._metrics)(scope, receive, send)
            return
        await self._app(scope, receive, send)


class LoadSheddingMiddleware:
    """Answers 503 with ``Retry-After`` at once when too many API requests are in progress."""

    def __init__(self, app: ASGIApp, *, limit: int, metrics: Metrics) -> None:
        self._app = app
        self._limit = limit
        self._metrics = metrics
        self._active = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not _is_api(scope):
            await self._app(scope, receive, send)
            return
        if self._active >= self._limit:
            self._metrics.shed.inc()
            error = Overloaded(retry_after=random.uniform(1, 3))  # noqa: S311 - spreads out the retries
            await problem_response(error, self._metrics)(scope, receive, send)
            return
        self._active += 1
        try:
            await self._app(scope, receive, send)
        finally:
            self._active -= 1


class UploadSizeMiddleware:
    """Refuses a body whose declared length is too large. Starlette's own limit, which runs next, stops a body that is
    longer than declared; it would answer a declared one in plain text, without the error code clients rely on."""

    def __init__(self, app: ASGIApp, *, max_bytes: int, metrics: Metrics) -> None:
        self._app = app
        self._max_bytes = max_bytes
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        length = Headers(scope=scope).get("content-length", "") if scope["type"] == "http" else ""
        if length.isdecimal() and int(length) > self._max_bytes:
            error = PayloadTooLarge(details={"max_bytes": self._max_bytes})
            await problem_response(error, self._metrics)(scope, receive, send)
            return
        await self._app(scope, receive, send)
