"""The worker process: takes uploads from the queue and indexes them."""

from __future__ import annotations

import asyncio
import logging
import signal

from agentic_rag.bootstrap import build_engine
from agentic_rag.core.errors import ConfigurationError
from agentic_rag.core.logging import configure_logging
from agentic_rag.core.settings import Settings, load_settings

__all__ = ["run_worker"]

logger = logging.getLogger(__name__)


def run_worker() -> None:
    settings = load_settings()
    if settings.redis_url is None:
        raise ConfigurationError("a worker needs AGENTIC_RAG_REDIS_URL; without it the server indexes uploads itself")
    configure_logging(settings.log_level, as_json=settings.log_json)
    asyncio.run(_work(settings))


async def _work(settings: Settings) -> None:
    engine = await build_engine(settings)
    work = asyncio.create_task(engine.jobs.work())
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: loop.call_soon_threadsafe(work.cancel))
    logger.info("worker started")
    try:
        await work
    except asyncio.CancelledError:
        logger.info("worker stopping")
    finally:
        await engine.aclose()
