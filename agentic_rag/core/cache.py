"""A cache shared by every process (Redis), or kept in this process when no Redis is configured.

It is built on cashews, which treats an unreachable Redis as a cache miss: a lookup never fails a request.
"""

from __future__ import annotations

import hashlib
from typing import TypeVar

from cashews import Cache
from cashews.exceptions import CacheBackendInteractionError
from pydantic import BaseModel

from agentic_rag.core.errors import QueueUnavailable
from agentic_rag.core.settings import Settings

__all__ = ["SharedCache", "digest"]

M = TypeVar("M", bound=BaseModel)

_INDEX_VERSION = "agentic-rag:index-version"
_MAX_LOCAL_ENTRIES = 10_000


def digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


class SharedCache:
    def __init__(self, settings: Settings) -> None:
        self._cache = Cache()
        if settings.redis_url:
            self._cache.setup(settings.redis_url.get_secret_value(), socket_connect_timeout=2, socket_timeout=5)
        else:
            self._cache.setup("mem://", size=_MAX_LOCAL_ENTRIES)

    async def get_model(self, key: str, model: type[M]) -> M | None:
        value = await self._cache.get(f"agentic-rag:{key}")
        return model.model_validate_json(value) if value else None

    async def set_model(self, key: str, value: BaseModel, *, seconds: int) -> None:
        await self._cache.set(f"agentic-rag:{key}", value.model_dump_json(), expire=seconds)

    async def index_version(self) -> int:
        """Part of the key of everything derived from the index, so a change to the index makes it unreachable."""
        return int(await self._cache.get(_INDEX_VERSION) or 0)

    async def index_changed(self) -> None:
        await self._cache.incr(_INDEX_VERSION)

    async def put_upload(self, job_id: str, data: bytes, *, seconds: int) -> None:
        """Unlike a cached value, an upload must not be lost silently."""
        if not await self._cache.set(f"agentic-rag:upload:{job_id}", data, expire=seconds):
            raise QueueUnavailable()

    async def get_upload(self, job_id: str) -> bytes | None:
        data: bytes | None = await self._cache.get(f"agentic-rag:upload:{job_id}")
        return data

    async def delete_upload(self, job_id: str) -> None:
        await self._cache.delete(f"agentic-rag:upload:{job_id}")

    async def check(self) -> None:
        try:
            await self._cache.ping()
        except CacheBackendInteractionError as exc:
            raise QueueUnavailable() from exc

    async def aclose(self) -> None:
        await self._cache.close()
 