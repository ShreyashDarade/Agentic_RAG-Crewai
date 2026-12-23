"""Prometheus metrics. HTTP metrics come from ``prometheus-fastapi-instrumentator``; the rest are ours."""

from __future__ import annotations

from crewai.events import LLMCallCompletedEvent, crewai_event_bus
from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, generate_latest
from prometheus_fastapi_instrumentator import Instrumentator

from agentic_rag.core.schemas import ReadyResponse

__all__ = ["CONTENT_TYPE_LATEST", "Metrics"]

# Answering waits for a model, so the buckets go well above the usual second.
_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.errors = Counter("agentic_rag_errors", "Errors returned, by code", ["code"], registry=self.registry)
        self.shed = Counter(
            "agentic_rag_load_shed", "Requests refused because the server was full", registry=self.registry
        )
        self.queue_depth = Gauge("agentic_rag_queue_depth", "Uploads waiting or running", registry=self.registry)
        self._llm_tokens = Counter(
            "agentic_rag_llm_tokens", "Tokens used by the language model", ["kind"], registry=self.registry
        )
        crewai_event_bus.on(LLMCallCompletedEvent)(self._count_tokens)
        self._ready = Gauge("agentic_rag_ready", "1 if every dependency is ready", registry=self.registry)
        self._dependency_up = Gauge(
            "agentic_rag_dependency_up", "1 if the last check passed", ["dependency"], registry=self.registry
        )

    def instrument(self, app: FastAPI) -> None:
        Instrumentator(
            registry=self.registry,
            should_instrument_requests_inprogress=True,
            inprogress_name="agentic_rag_http_requests_in_flight",
        ).instrument(app, metric_namespace="agentic_rag", latency_lowr_buckets=_LATENCY_BUCKETS)

    def _count_tokens(self, _: object, event: LLMCallCompletedEvent) -> None:
        usage = event.usage or {}
        for kind in ("prompt", "completion"):
            self._llm_tokens.labels(kind).inc(usage.get(f"{kind}_tokens") or 0)

    def set_readiness(self, report: ReadyResponse) -> None:
        self._ready.set(report.ready)
        for name, state in report.checks.items():
            self._dependency_up.labels(name).set(state == "ok")

    def render(self) -> bytes:
        return generate_latest(self.registry)
