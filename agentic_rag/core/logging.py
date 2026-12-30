"""Logging with structlog: one JSON object per line, each with the request id. Modules log with ``logging`` as usual."""

from __future__ import annotations

import logging
import sys

import structlog
from asgi_correlation_id import correlation_id
from structlog.typing import EventDict, Processor, WrappedLogger

__all__ = ["configure_logging"]


def _add_request_id(_: WrappedLogger, __: str, event: EventDict) -> EventDict:
    event["request_id"] = correlation_id.get()
    event.pop("color_message", None)  # uvicorn's copy of the message with terminal colours
    return event


def configure_logging(level: str, *, as_json: bool) -> None:
    processors: list[Processor] = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.ExtraAdder(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _add_request_id,
    ]
    renderer: list[Processor] = [structlog.dev.ConsoleRenderer()]
    if as_json:
        renderer = [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=processors,
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *renderer],
        )
    )
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # The access log is ours: uvicorn's and httpx's lines contain raw paths and query strings.
    for noisy in ("uvicorn.access", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
 