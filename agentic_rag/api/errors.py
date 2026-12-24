"""Every error leaves the server as RFC 9457 ``application/problem+json`` with a stable ``code``."""

from __future__ import annotations

from asgi_correlation_id import correlation_id
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from agentic_rag.api.metrics import Metrics
from agentic_rag.core.errors import MethodNotAllowed, NotFound, PayloadTooLarge, RagError, ValidationFailed

__all__ = ["install_error_handlers", "problem_response"]

_BY_STATUS: dict[int, type[RagError]] = {404: NotFound, 405: MethodNotAllowed, 413: PayloadTooLarge}


def problem_response(error: RagError, metrics: Metrics) -> JSONResponse:
    metrics.errors.labels(error.code).inc()
    error.request_id = correlation_id.get()
    headers = {}
    if error.http_status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if error.retry_after is not None:
        headers["Retry-After"] = str(max(1, round(error.retry_after)))
    return JSONResponse(
        error.to_problem(), status_code=error.http_status, media_type="application/problem+json", headers=headers
    )


def install_error_handlers(app: FastAPI, metrics: Metrics) -> None:
    @app.exception_handler(RagError)
    async def on_rag_error(request: Request, exc: RagError) -> JSONResponse:
        return problem_response(exc, metrics)

    @app.exception_handler(RequestValidationError)
    async def on_invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The location and the message, never the submitted value: it may be a secret.
        errors = [{"loc": [str(part) for part in e["loc"]], "msg": str(e["msg"])} for e in exc.errors()]
        return problem_response(ValidationFailed(details={"errors": errors}), metrics)

    @app.exception_handler(HTTPException)
    async def on_http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return problem_response(_BY_STATUS.get(exc.status_code, ValidationFailed)(), metrics)
 