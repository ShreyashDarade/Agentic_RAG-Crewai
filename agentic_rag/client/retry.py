"""When the HTTP client tries again: tenacity does the waiting and counting, this module holds the rules."""

from __future__ import annotations

import email.utils
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    stop_any,
    stop_before_delay,
    wait_random_exponential,
)

from agentic_rag.core.errors import RagError

__all__ = ["FailedAttempt", "RetryPolicy", "parse_retry_after"]

T = TypeVar("T")


class FailedAttempt(Exception):
    """One attempt failed. ``wait`` is how long the server asked us to wait, if it did."""

    def __init__(self, error: RagError, *, retryable: bool, wait: float | None = None) -> None:
        super().__init__(str(error))
        self.error = error
        self.retryable = retryable
        self.wait = wait


@dataclass
class RetryPolicy:
    """Up to ``max_retries`` retries with full-jitter exponential backoff. Across calls, retries are limited to a budget
    that refills over time, so a failing server is not flooded."""

    max_retries: int = 2
    base_delay: float = 0.5
    max_delay: float = 8.0
    retry_after_cap: float = 60.0
    budget: float = 10.0
    budget_refill_per_second: float = 1.0
    _tokens: float = field(init=False, repr=False)
    _refilled_at: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_retries < 0 or self.base_delay < 0 or self.max_delay < self.base_delay:
            raise ValueError("invalid retry policy")
        self._tokens = self.budget
        self._refilled_at = time.monotonic()

    async def run(self, attempt: Callable[[], Awaitable[T]], *, deadline_seconds: float) -> T:
        """Call ``attempt`` until it succeeds or may not be retried; raises the last attempt's error."""
        retrying = AsyncRetrying(
            retry=retry_if_exception(self._may_retry),
            wait=self._wait,
            stop=stop_any(stop_after_attempt(self.max_retries + 1), stop_before_delay(deadline_seconds)),
            before_sleep=self._spend,
            reraise=True,
        )
        try:
            return await retrying(attempt)
        except FailedAttempt as failure:
            raise failure.error from failure.__cause__

    def _may_retry(self, exc: BaseException) -> bool:
        if not isinstance(exc, FailedAttempt) or not exc.retryable or (exc.wait or 0) > self.retry_after_cap:
            return False
        now = time.monotonic()
        self._tokens = min(self.budget, self._tokens + (now - self._refilled_at) * self.budget_refill_per_second)
        self._refilled_at = now
        return self._tokens >= 1

    def _spend(self, _: RetryCallState) -> None:
        self._tokens -= 1

    def _wait(self, state: RetryCallState) -> float:
        failure = state.outcome.exception() if state.outcome else None
        if isinstance(failure, FailedAttempt) and failure.wait is not None:
            return failure.wait
        return wait_random_exponential(multiplier=self.base_delay, max=self.max_delay)(state)


def parse_retry_after(value: str | None) -> float | None:
    """``Retry-After`` in seconds from now: a number or an HTTP date. Anything else is ignored."""
    if value is None:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():
        return float(value)
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None
