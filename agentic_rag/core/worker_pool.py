"""Runs blocking or CPU-bound calls on AnyIO worker threads with a bound on how many run and wait.

``anyio.to_thread`` frees its limiter as soon as an abandoned call's task is cancelled, although the thread is still
busy. Here the call runs in its own shielded task, so a request that gives up does not make room for another thread
until the first one has really finished.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, TypeVar

import anyio.to_thread
from anyio import CapacityLimiter

from agentic_rag.core.errors import Overloaded, RagError

__all__ = ["WorkerPool"]

T = TypeVar("T")


class WorkerPool:
    def __init__(self, workers: int, *, max_waiting: int = 64, saturated: Callable[[], RagError] = Overloaded) -> None:
        self._workers = workers
        self._capacity = workers + max_waiting
        self._saturated = saturated
        self._limiter: CapacityLimiter | None = None  # bound to the event loop that first uses the pool
        self._calls: set[asyncio.Task[Any]] = set()

    async def run(self, function: Callable[..., T], /, *args: Any) -> T:
        if len(self._calls) >= self._capacity:
            raise self._saturated()
        if self._limiter is None:
            self._limiter = CapacityLimiter(self._workers)
        started = False

        def call() -> T:
            nonlocal started
            started = True
            return function(*args)

        task = asyncio.create_task(anyio.to_thread.run_sync(call, limiter=self._limiter))
        self._calls.add(task)
        task.add_done_callback(self._finished)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not started:
                task.cancel()  # still queued: it never needs to run
            raise

    def _finished(self, task: asyncio.Task[Any]) -> None:
        self._calls.discard(task)
        if not task.cancelled():
            task.exception()  # mark it as retrieved: the caller may have stopped waiting
