"""Runs the HTTP API with uvicorn: ``agentic-rag serve``, or ``uvicorn --factory agentic_rag.api.server:create``."""

from __future__ import annotations

import asyncio
import logging
import socket

import uvicorn
from fastapi import FastAPI

from agentic_rag.api.app import create_app
from agentic_rag.core.logging import configure_logging
from agentic_rag.core.settings import Settings, load_settings

__all__ = ["create", "run_server"]

logger = logging.getLogger(__name__)

_GRACEFUL_SHUTDOWN_SECONDS = 30


def create(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()  # fails before a port is bound
    configure_logging(settings.log_level, as_json=settings.log_json)
    if settings.allow_unauthenticated:
        logger.warning("AGENTIC_RAG_ALLOW_UNAUTHENTICATED is set: every route is open")
    return create_app(settings)


class _DrainingServer(uvicorn.Server):
    """uvicorn closes its socket before the application hears about a shutdown. This reports "not ready" first and
    waits, so a load balancer can stop sending requests while they are still answered."""

    def __init__(self, config: uvicorn.Config, *, app: FastAPI, drain_seconds: float) -> None:
        super().__init__(config)
        self._app = app
        self._drain_seconds = drain_seconds

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._app.state.draining = True
        logger.info("draining", extra={"seconds": self._drain_seconds})
        await asyncio.sleep(self._drain_seconds)
        await super().shutdown(sockets=sockets)


def run_server(host: str, port: int) -> None:
    settings = load_settings()
    app = create(settings)
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_SECONDS,
        log_config=None,  # keep our JSON logging
        access_log=False,  # AccessLogMiddleware logs requests, without query strings
    )
    _DrainingServer(config, app=app, drain_seconds=settings.shutdown_drain_seconds).run()
