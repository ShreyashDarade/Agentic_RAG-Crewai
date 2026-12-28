"""Calls a server over HTTP.

What is retried:

* never sent (no connection) or refused before any work (429, 503): every call;
* ambiguous (connection lost after sending, 408, 502, 504): every call too, because all of them are idempotent;
* a timeout while waiting for the answer: never, because the work may still be running.

``timeout`` limits the whole call, including retries.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Collection
from typing import Any, TypeVar
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ValidationError

from agentic_rag.client.retry import FailedAttempt, RetryPolicy, parse_retry_after
from agentic_rag.core.errors import (
    ClientTimeout,
    ConnectionFailed,
    DocumentNotFound,
    InvalidResponse,
    RagError,
    RagStatusError,
    UsageError,
    error_from_problem,
)
from agentic_rag.core.schemas import (
    DeleteResult,
    DocumentInfo,
    DocumentList,
    Job,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
    SearchRequest,
    SearchResponse,
)

__all__ = ["HttpTransport"]

M = TypeVar("M", bound=BaseModel)

_NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_REFUSED = {429, 503}
_AMBIGUOUS = {408, 502, 504}


class HttpTransport:
    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        owns_client: bool,
        api_key: str | None,
        timeout: float,
        connect_timeout: float,
        retry: RetryPolicy,
    ) -> None:
        self._client = client
        self._owns_client = owns_client
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = timeout
        self._connect_timeout = connect_timeout
        self._retry = retry
        self._closed = False

    async def query(self, request: QueryRequest) -> QueryResponse:
        return await self._call(QueryResponse, "POST", "/v1/query", json=_body(request))

    async def search(self, request: SearchRequest) -> SearchResponse:
        return await self._call(SearchResponse, "POST", "/v1/search", json=_body(request))

    async def submit_document(self, name: str, data: bytes) -> Job:
        files = {"file": (name, data, "application/octet-stream")}
        return await self._call(Job, "POST", "/v1/documents", files=files)

    async def get_job(self, job_id: str) -> Job:
        return await self._call(Job, "GET", f"/v1/jobs/{quote(job_id, safe='')}")

    async def list_documents(self, *, limit: int, page_token: str | None) -> DocumentList:
        params = {"limit": limit} | ({"page_token": page_token} if page_token is not None else {})
        return await self._call(DocumentList, "GET", "/v1/documents", params=params)

    async def get_document(self, document_id: str) -> DocumentInfo:
        return await self._call(DocumentInfo, "GET", _document_path(document_id))

    async def delete_document(self, document_id: str) -> DeleteResult:
        path = _document_path(document_id)
        already_deleted = DeleteResult(document_id=document_id, chunks_deleted=0)
        return await self._call(DeleteResult, "DELETE", path, if_gone_after_retry=already_deleted)

    async def ready(self) -> ReadyResponse:
        return await self._call(ReadyResponse, "GET", "/readyz", accept=(200, 503))

    async def aclose(self) -> None:
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def _call(
        self,
        model: type[M],
        method: str,
        path: str,
        *,
        accept: Collection[int] = (200, 202),
        if_gone_after_retry: M | None = None,
        **request: Any,
    ) -> M:
        if self._closed:
            raise UsageError("the client is closed")
        request_id = uuid.uuid4().hex  # the same for every attempt of this call
        headers = {**self._headers, "X-Request-ID": request_id}
        deadline = time.monotonic() + self._timeout
        may_have_worked = False  # an earlier attempt was lost after it was sent

        async def attempt() -> M:
            nonlocal may_have_worked
            remaining = max(0.001, deadline - time.monotonic())
            limits = httpx.Timeout(remaining, connect=min(self._connect_timeout, remaining))
            try:
                # httpx limits each socket operation; this limits the whole attempt.
                async with asyncio.timeout(remaining):
                    response = await self._client.request(method, path, headers=headers, timeout=limits, **request)
            except _NEVER_SENT as exc:
                raise FailedAttempt(ConnectionFailed(request_id=request_id), retryable=True) from exc
            except (TimeoutError, httpx.ReadTimeout) as exc:
                raise ClientTimeout(request_id=request_id) from exc
            except (httpx.InvalidURL, httpx.UnsupportedProtocol) as exc:
                raise UsageError("the base URL is not usable") from exc
            except httpx.TransportError as exc:
                may_have_worked = True
                raise FailedAttempt(ConnectionFailed(request_id=request_id), retryable=True) from exc
            except httpx.HTTPError as exc:
                raise ConnectionFailed(request_id=request_id) from exc
            if response.status_code in accept:
                return _parse(model, response)
            error = _error(response, request_id)
            if if_gone_after_retry is not None and may_have_worked and isinstance(error, DocumentNotFound):
                return if_gone_after_retry
            may_have_worked = may_have_worked or response.status_code in _AMBIGUOUS
            raise FailedAttempt(
                error,
                retryable=response.status_code in _REFUSED | _AMBIGUOUS,
                wait=parse_retry_after(response.headers.get("retry-after")),
            )

        return await self._retry.run(attempt, deadline_seconds=self._timeout)


def _body(request: BaseModel) -> dict[str, Any]:
    return request.model_dump(mode="json", exclude_none=True)


def _document_path(document_id: str) -> str:
    # These survive percent-encoding and would be normalised into another route. No document has such an id.
    if document_id in {"", ".", ".."}:
        raise DocumentNotFound()
    return "/v1/documents/" + quote(document_id, safe="")


def _parse[M: BaseModel](model: type[M], response: httpx.Response) -> M:
    try:
        return model.model_validate_json(response.content)
    except ValidationError as exc:
        raise InvalidResponse(request_id=response.headers.get("x-request-id")) from exc


def _error(response: httpx.Response, request_id: str) -> RagError:
    request_id = response.headers.get("x-request-id") or request_id
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and "code" in body:
        error = error_from_problem(body, status=response.status_code)
        error.request_id = error.request_id or request_id
        return error
    status = response.status_code
    return RagStatusError(server_code=f"HTTP_{status}", status=status, request_id=request_id)
 