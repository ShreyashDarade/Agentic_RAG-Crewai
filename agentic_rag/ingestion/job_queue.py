"""Background ingestion with Taskiq.

With ``AGENTIC_RAG_REDIS_URL`` set, jobs wait in a Redis stream and ``agentic-rag worker`` processes run them; a job
whose worker dies is given to another one. Without it, jobs run in this process and are lost when it stops.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError
from taskiq import AsyncBroker, InMemoryBroker, TaskiqResult
from taskiq.api import run_receiver_task
from taskiq.depends.progress_tracker import TaskProgress
from taskiq_redis import RedisAsyncResultBackend, RedisStreamBroker
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential

from agentic_rag.core.cache import SharedCache
from agentic_rag.core.errors import JobNotFound, QueueUnavailable, RagError, UploadExpired
from agentic_rag.core.schemas import IngestResult, Job, ProblemDetails
from agentic_rag.core.settings import Settings

__all__ = ["JobQueue"]

logger = logging.getLogger(__name__)

_STREAM = "agentic-rag:ingest"
_GROUP = "agentic-rag"
_JOB_SECONDS = 24 * 3600  # how long a job, and the upload it still needs, are kept
_ATTEMPTS = 3
_TRANSIENT = {429, 502, 503}  # HTTP status of errors that a dependency may recover from

Ingest = Callable[[str, bytes], Awaitable[IngestResult]]


class JobQueue:
    def __init__(self, settings: Settings, cache: SharedCache, ingest: Ingest) -> None:
        self._cache = cache
        self._ingest = ingest
        self._concurrency = settings.max_concurrent_ingests
        self._url = settings.redis_url.get_secret_value() if settings.redis_url else None
        self._broker: AsyncBroker = InMemoryBroker(max_stored_results=1000)
        if self._url:
            self._broker = RedisStreamBroker(
                self._url,
                queue_name=_STREAM,
                consumer_group_name=_GROUP,
                consumer_id="0",  # also take jobs queued before the first worker started
                maxlen=100_000,
                idle_timeout=round(settings.ingest_deadline_seconds * (_ATTEMPTS + 1) * 1000),
                unacknowledged_lock_timeout=60,
            ).with_result_backend(RedisAsyncResultBackend(self._url, result_ex_time=_JOB_SECONDS))

        async def ingest_document(name: str, job_id: str) -> dict[str, Any]:
            return (await self._run(name, job_id)).model_dump(mode="json")

        self._task = self._broker.register_task(ingest_document, task_name="ingest_document")

    async def start(self) -> None:
        with _queue_errors():
            await self._broker.startup()

    async def aclose(self) -> None:
        await self._broker.shutdown()

    async def submit(self, name: str, data: bytes) -> Job:
        job = Job(id=uuid.uuid4().hex, status="queued")
        await self._cache.put_upload(job.id, data, seconds=_JOB_SECONDS)
        with _queue_errors():
            await self._report(job)
            await self._task.kicker().with_task_id(job.id).kiq(name, job.id)
        return job

    async def get(self, job_id: str) -> Job:
        backend = self._broker.result_backend
        with _queue_errors():
            if await backend.is_result_ready(job_id):
                result: TaskiqResult[Any] = await backend.get_result(job_id)
                if not result.is_err:
                    return Job.model_validate(result.return_value)
                return _failed(job_id, RagError())
            progress = await backend.get_progress(job_id)
        if progress is None:
            raise JobNotFound()
        return Job.model_validate(progress.meta)

    async def work(self) -> None:
        """Run jobs until cancelled."""
        await run_receiver_task(self._broker, max_async_tasks=self._concurrency, run_startup=False)

    async def depth(self) -> int:
        """Jobs waiting or running. Always 0 without Redis, where a job starts at once."""
        if self._url is None:
            return 0
        with _queue_errors():
            async with Redis.from_url(self._url, socket_connect_timeout=2, socket_timeout=5) as redis:
                groups = await redis.xinfo_groups(_STREAM)
        return sum(int(group["pending"]) + int(group.get("lag") or 0) for group in groups)

    async def _run(self, name: str, job_id: str) -> Job:
        await self._report(Job(id=job_id, status="running"))
        try:
            data = await self._cache.get_upload(job_id)
            if data is None:
                raise UploadExpired()
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(_is_transient),
                wait=wait_random_exponential(multiplier=1, max=20),
                stop=stop_after_attempt(_ATTEMPTS),
                reraise=True,
            ):
                with attempt:
                    result = await self._ingest(name, data)
        except RagError as exc:
            logger.warning("ingest failed", extra={"job_id": job_id, "code": exc.code})
            job = _failed(job_id, exc)
        except Exception:
            logger.exception("ingest failed", extra={"job_id": job_id})
            job = _failed(job_id, RagError())
        else:
            logger.info("ingest succeeded", extra={"job_id": job_id, "document_id": result.document.id})
            job = Job(id=job_id, status="succeeded", result=result)
        await self._cache.delete_upload(job_id)
        return job

    async def _report(self, job: Job) -> None:
        progress = TaskProgress(state=job.status, meta=job.model_dump(mode="json"))
        await self._broker.result_backend.set_progress(job.id, progress)


@contextmanager
def _queue_errors() -> Iterator[None]:
    try:
        yield
    except (RedisError, OSError) as exc:
        raise QueueUnavailable() from exc


def _failed(job_id: str, error: RagError) -> Job:
    return Job(id=job_id, status="failed", error=ProblemDetails.model_validate(error.to_problem()))


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, RagError) and exc.http_status in _TRANSIENT
 