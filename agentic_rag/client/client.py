"""``Client`` and ``AsyncClient``: the same methods, blocking and not.

    with Client("https://rag.example.com", api_key="...") as rag:
        rag.ingest_document("handbook.pdf", Path("handbook.pdf"))
        print(rag.query("How many vacation days do new hires get?").answer)

A failed call raises a :class:`agentic_rag.core.errors.RagError` subclass with a stable ``code``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO, TypeVar
from urllib.parse import urlsplit

import httpx
from anyio.from_thread import BlockingPortal, start_blocking_portal
from pydantic import ValidationError

from agentic_rag.client.http_transport import HttpTransport
from agentic_rag.client.retry import RetryPolicy
from agentic_rag.core.errors import ClientTimeout, UsageError, ValidationFailed, error_from_problem
from agentic_rag.core.schemas import (
    DeleteResult,
    DocumentInfo,
    DocumentList,
    IngestResult,
    Job,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
    SearchRequest,
    SearchResponse,
)

__all__ = ["AsyncClient", "Client"]

T = TypeVar("T")
_FIRST_POLL_SECONDS, _LAST_POLL_SECONDS = 0.1, 2.0
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
ENV_API_KEY = "AGENTIC_RAG_API_KEY"


def _validated[T](build: Callable[[], T]) -> T:
    """Build a request model; invalid input raises ``ValidationFailed`` exactly like the server does."""
    try:
        return build()
    except ValidationError as exc:
        errors = [{"loc": [str(p) for p in e["loc"]], "msg": str(e["msg"])} for e in exc.errors()]
        raise ValidationFailed(details={"errors": errors}) from None


def _read_upload(data: bytes | bytearray | memoryview | BinaryIO | Path) -> bytes:
    """Bytes of the upload. A file object is read from its current position to the end."""
    if isinstance(data, bytes | bytearray | memoryview):
        return bytes(data)
    if isinstance(data, Path):
        return data.read_bytes()
    return data.read()


def _http_transport(
    base_url: str,
    api_key: str | None,
    timeout: float,
    connect_timeout: float,
    retry: RetryPolicy | None,
    http_client: httpx.AsyncClient | None,
    verify: bool | str,
    allow_insecure: bool,
) -> HttpTransport:
    env_key = os.environ.get(ENV_API_KEY)
    if api_key and env_key and api_key != env_key:
        raise UsageError(f"api_key conflicts with {ENV_API_KEY}; pass only one")
    key = api_key or env_key or None
    if http_client is not None and not str(http_client.base_url):
        raise UsageError("a supplied http_client must have base_url set")
    # A supplied client sends to its own base URL, so that is the one the plain-http check must look at.
    parts = urlsplit(str(http_client.base_url) if http_client is not None else base_url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise UsageError("base_url must be an http(s) URL")
    if key and parts.scheme == "http" and parts.hostname not in _LOCAL_HOSTS and not allow_insecure:
        raise UsageError("refusing to send an API key over plain http to a non-local host (allow_insecure=True)")
    if http_client is not None and verify is not True:
        raise UsageError("pass either http_client or verify, not both: verify would be ignored")
    if timeout <= 0 or connect_timeout <= 0:
        raise UsageError("timeouts must be positive")
    owns = http_client is None
    client = http_client or httpx.AsyncClient(base_url=base_url.rstrip("/"), verify=verify)
    return HttpTransport(
        client=client,
        owns_client=owns,
        api_key=key,
        timeout=timeout,
        connect_timeout=connect_timeout,
        retry=retry or RetryPolicy(),
    )


class AsyncClient:
    """Use as ``async with`` or call :meth:`aclose`."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        connect_timeout: float = 5.0,
        retry: RetryPolicy | None = None,
        http_client: httpx.AsyncClient | None = None,
        verify: bool | str = True,
        allow_insecure: bool = False,
    ) -> None:
        """``api_key`` defaults to ``AGENTIC_RAG_API_KEY``. ``timeout`` covers a whole call with its retries."""
        self._transport = _http_transport(
            base_url, api_key, timeout, connect_timeout, retry, http_client, verify, allow_insecure
        )

    async def query(
        self, question: str, *, top_k: int | None = None, document_ids: list[str] | None = None
    ) -> QueryResponse:
        request = _validated(lambda: QueryRequest(question=question, top_k=top_k, document_ids=document_ids))
        return await self._transport.query(request)

    async def search(
        self, query: str, *, top_k: int | None = None, document_ids: list[str] | None = None
    ) -> SearchResponse:
        request = _validated(lambda: SearchRequest(query=query, top_k=top_k, document_ids=document_ids))
        return await self._transport.search(request)

    async def ingest_document(
        self, name: str, data: bytes | BinaryIO | Path, *, wait_seconds: float = 300.0
    ) -> IngestResult:
        """Upload a document and wait until it is indexed."""
        job = await self.submit_document(name, data)
        try:
            async with asyncio.timeout(wait_seconds):
                delay = _FIRST_POLL_SECONDS
                while job.status in {"queued", "running"}:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, _LAST_POLL_SECONDS)
                    job = await self.get_job(job.id)
        except TimeoutError as exc:
            raise ClientTimeout(f"job {job.id} is still {job.status}") from exc
        if job.result is None:
            raise error_from_problem(job.error.model_dump() if job.error else {})
        return job.result

    async def submit_document(self, name: str, data: bytes | BinaryIO | Path) -> Job:
        """Upload a document without waiting; follow it with :meth:`get_job`."""
        return await self._transport.submit_document(name, _read_upload(data))

    async def get_job(self, job_id: str) -> Job:
        return await self._transport.get_job(job_id)

    async def list_documents(self, *, limit: int = 50, page_token: str | None = None) -> DocumentList:
        return await self._transport.list_documents(limit=limit, page_token=page_token)

    async def iter_documents(self, *, page_size: int = 50) -> AsyncIterator[DocumentInfo]:
        token: str | None = None
        while True:
            page = await self._transport.list_documents(limit=page_size, page_token=token)
            for item in page.items:
                yield item
            token = page.next_page_token
            if token is None:
                return

    async def get_document(self, document_id: str) -> DocumentInfo:
        return await self._transport.get_document(document_id)

    async def delete_document(self, document_id: str) -> DeleteResult:
        return await self._transport.delete_document(document_id)

    async def ready(self) -> ReadyResponse:
        """Dependency readiness. Returns the report even when not ready (it does not raise)."""
        return await self._transport.ready()

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def __aenter__(self) -> AsyncClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


class Client:
    """Blocking client with the methods of :class:`AsyncClient`, which it runs on an event loop in a background thread.

    Do not call it from inside a running event loop: that raises ``UsageError``. Use ``AsyncClient`` there.
    """

    def __init__(self, base_url: str, **options: Any) -> None:
        """The options are those of :class:`AsyncClient`."""
        self._async = AsyncClient(base_url, **options)
        self._pid = os.getpid()
        self._closing = threading.Lock()
        self._loop = start_blocking_portal(name="agentic-rag-client")
        self._portal: BlockingPortal | None = self._loop.__enter__()
        # A client that is dropped without close() must not leave its thread running.
        self._stop = weakref.finalize(self, _stop_portal, self._loop, self._portal)

    def _run(self, call: Callable[[], Awaitable[T]]) -> T:
        if os.getpid() != self._pid:  # the background thread does not exist in a forked child
            raise UsageError("this client was created before fork(); create a new Client in the child process")
        if _inside_event_loop():
            raise UsageError("a blocking client was called inside a running event loop; use AsyncClient there")
        portal = self._portal
        if portal is None:
            raise UsageError("the client is closed")
        try:
            return portal.call(call)
        except (concurrent.futures.CancelledError, asyncio.CancelledError):
            raise UsageError("the client was closed while this call was in flight") from None

    def query(self, question: str, *, top_k: int | None = None, document_ids: list[str] | None = None) -> QueryResponse:
        return self._run(lambda: self._async.query(question, top_k=top_k, document_ids=document_ids))

    def search(self, query: str, *, top_k: int | None = None, document_ids: list[str] | None = None) -> SearchResponse:
        return self._run(lambda: self._async.search(query, top_k=top_k, document_ids=document_ids))

    def ingest_document(self, name: str, data: bytes | BinaryIO | Path, *, wait_seconds: float = 300.0) -> IngestResult:
        return self._run(lambda: self._async.ingest_document(name, data, wait_seconds=wait_seconds))

    def submit_document(self, name: str, data: bytes | BinaryIO | Path) -> Job:
        return self._run(lambda: self._async.submit_document(name, data))

    def get_job(self, job_id: str) -> Job:
        return self._run(lambda: self._async.get_job(job_id))

    def list_documents(self, *, limit: int = 50, page_token: str | None = None) -> DocumentList:
        return self._run(lambda: self._async.list_documents(limit=limit, page_token=page_token))

    def iter_documents(self, *, page_size: int = 50) -> Iterator[DocumentInfo]:
        token: str | None = None
        while True:
            page = self.list_documents(limit=page_size, page_token=token)
            yield from page.items
            token = page.next_page_token
            if token is None:
                return

    def get_document(self, document_id: str) -> DocumentInfo:
        return self._run(lambda: self._async.get_document(document_id))

    def delete_document(self, document_id: str) -> DeleteResult:
        return self._run(lambda: self._async.delete_document(document_id))

    def ready(self) -> ReadyResponse:
        return self._run(lambda: self._async.ready())

    def close(self) -> None:
        """Cancel the calls in flight and release everything. Safe to call twice."""
        with self._closing:
            portal, self._portal = self._portal, None
        if portal is None or os.getpid() != self._pid:
            return
        try:
            portal.call(self._async.aclose)
        finally:
            self._stop()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _inside_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _stop_portal(loop: Any, portal: BlockingPortal) -> None:
    portal.call(portal.stop, True)
    loop.__exit__(None, None, None)
 