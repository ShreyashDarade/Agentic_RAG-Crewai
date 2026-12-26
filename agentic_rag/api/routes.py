"""The HTTP routes. Each one parses the request, calls the engine and returns its answer."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse

from agentic_rag.api.dependencies import EngineDep
from agentic_rag.api.metrics import CONTENT_TYPE_LATEST
from agentic_rag.api.security import require_api_key
from agentic_rag.core.schemas import (
    MAX_PAGE_SIZE,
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
from agentic_rag.engine import RagEngine

__all__ = ["operations", "v1"]

logger = logging.getLogger(__name__)

v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])
operations = APIRouter(tags=["operations"])


@v1.post("/query", operation_id="query", tags=["query"])
async def query(body: QueryRequest, engine: EngineDep) -> QueryResponse:
    """Answer a question from the indexed documents, with citations."""
    return await engine.query(body)


@v1.post("/search", operation_id="search", tags=["query"])
async def search(body: SearchRequest, engine: EngineDep) -> SearchResponse:
    """Return the best matching chunks without generating an answer."""
    return await engine.search(body)


@v1.post("/documents", operation_id="submit_document", tags=["documents"], status_code=202)
async def submit_document(response: Response, file: Annotated[UploadFile, File()], engine: EngineDep) -> Job:
    """Queue a file for indexing and return its job. Uploading the same content again changes nothing."""
    job = await engine.submit_document(file.filename or "", await file.read())
    response.headers["Location"] = f"/v1/jobs/{job.id}"
    return job


@v1.get("/jobs/{job_id}", operation_id="get_job", tags=["documents"])
async def get_job(job_id: str, engine: EngineDep) -> Job:
    """How far an upload is: queued, running, succeeded (with the document) or failed (with the error)."""
    return await engine.get_job(job_id)


@v1.get("/documents", operation_id="list_documents", tags=["documents"])
async def list_documents(
    engine: EngineDep, limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = 50, page_token: str | None = None
) -> DocumentList:
    return await engine.list_documents(limit=limit, page_token=page_token)


@v1.get("/documents/{document_id}", operation_id="get_document", tags=["documents"])
async def get_document(document_id: str, engine: EngineDep) -> DocumentInfo:
    return await engine.get_document(document_id)


@v1.delete("/documents/{document_id}", operation_id="delete_document", tags=["documents"])
async def delete_document(document_id: str, engine: EngineDep) -> DeleteResult:
    return await engine.delete_document(document_id)


@operations.get("/healthz", operation_id="healthz")
async def healthz() -> dict[str, str]:
    """Liveness: the process answers. Checks no dependency, so an outage does not restart healthy servers."""
    return {"status": "ok"}


@operations.get("/readyz", operation_id="readyz", responses={503: {"model": ReadyResponse}})
async def readyz(request: Request, engine: EngineDep) -> Response:
    """Readiness: every dependency answers and the server is not shutting down."""
    report = await _readiness(request, engine)
    return JSONResponse(report.model_dump(), status_code=200 if report.ready else 503)


@operations.get("/metrics", operation_id="metrics", response_class=Response, dependencies=[Depends(require_api_key)])
async def metrics(request: Request, engine: EngineDep) -> Response:
    """Prometheus metrics. Readiness is checked first, so its gauges agree with ``/readyz``."""
    report = await _readiness(request, engine)
    if report.checks.get("queue") == "ok":
        request.app.state.metrics.queue_depth.set(await engine.jobs.depth())
    return Response(request.app.state.metrics.render(), media_type=CONTENT_TYPE_LATEST)


async def _readiness(request: Request, engine: RagEngine) -> ReadyResponse:
    if request.app.state.draining:
        report = ReadyResponse(ready=False, checks={"server": "draining"})
    else:
        report = await engine.ready()
    request.app.state.metrics.set_readiness(report)
    if not report.ready:
        logger.warning("not ready", extra={"checks": report.checks})
    return report
 