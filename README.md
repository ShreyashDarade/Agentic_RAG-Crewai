# Agentic RAG

Ask questions about your own documents and get answers with citations. Upload PDF, Word, PowerPoint, Excel, HTML, Markdown
or text files; a team of [CrewAI](https://docs.crewai.com) agents searches them, checks every quote against the source and
says so when the documents do not contain the answer.

## Run it

**With Docker** (two API servers behind nginx, two workers, Milvus, Redis, Prometheus):

```bash
cp .env.example .env        # fill in the two keys
docker compose up --build --wait
```

**Without Docker** (one process; also on Windows):

```bash
uv sync --extra local
export AGENTIC_RAG_API_KEYS=choose-a-key-of-16-characters-or-more
export AGENTIC_RAG_OPENAI_API_KEY=sk-...
export AGENTIC_RAG_MILVUS_URI=./milvus.db
uv run agentic-rag serve
```

Then ask something:

```python
from pathlib import Path
from agentic_rag import Client

with Client("http://127.0.0.1:8000", api_key="choose-a-key-of-16-characters-or-more") as rag:
    rag.ingest_document("handbook.pdf", Path("handbook.pdf"))
    answer = rag.query("How many vacation days do new hires get?")
    print(answer.answer)
    for source in answer.sources:
        print(source.document_name, source.page, source.snippet)
```

`AsyncClient` has the same methods for `await`. The interactive API documentation is at `/docs`.

## The code

```
agentic_rag/
  api/          the HTTP API: routes, API keys, limits, errors, metrics
  client/       the Python SDK for it
  core/         what the others share: settings, errors, request and response models, cache
  generation/   writing answers: the CrewAI flow, its agents, and a single-call alternative
  ingestion/    uploads: parsing, chunking, and the job queue
  prompts/      every prompt, as YAML and Markdown
  retrieval/    search: embedding, Milvus and Qdrant, reranking
  bootstrap.py  puts the parts together according to the settings
  engine.py     every operation, with its deadline and cache
  cli.py        the "agentic-rag" command
  worker.py     the process that indexes queued uploads
deploy/         Kubernetes manifests and Prometheus alerts
```

Every folder is one part of the system and has no subfolders; every file is named after the one thing in it. A package may
import only packages below it: `cli` → `api`, `client`, `worker` → `bootstrap` → `engine` → `generation` → `ingestion`,
`retrieval`, `prompts` → `core`. CI checks this.

## How an answer is made

`AGENTIC_RAG_ANSWER_PIPELINE=crewai` runs a CrewAI Flow ([answer_flow.py](agentic_rag/generation/answer_flow.py)):

1. **Search** with the question itself. If nothing is found, say so; no model is called.
2. The **planner** reads a preview of what was found and writes up to four better queries, which run in parallel.
3. The **researcher** extracts facts, each with an exact quote, and can search again. A guardrail looks every quote up in the
   chunk it names. Facts that cannot be proven are sent back once and then dropped.
4. The **writer** answers from the proven facts only.
5. The **reviewer** lists unsupported claims and omissions. Either sends the draft back once. An answer that still contains
   an unsupported claim is not given.

`direct`, the default outside Docker, makes one model call after one search. On eight files with `gpt-5.4-mini`, the crew
took 11 to 20 seconds and about 9,400 prompt tokens per question, and `direct` 2 to 3 seconds and about 3,400 tokens.

CrewAI features left out on purpose: memory and knowledge (they would carry one user's question into another's answer, and
have no way to delete a document), and a hierarchical process (a manager model decides the order, which the flow already
fixes, for more calls).

## HTTP API

| Request | |
|---|---|
| `POST /v1/documents` | Upload a file. Answers `202` with a job; the same content twice changes nothing. |
| `GET /v1/jobs/{id}` | `queued`, `running`, `succeeded` with the document, or `failed` with the error. |
| `GET /v1/documents`, `GET` or `DELETE /v1/documents/{id}` | List, look at or delete documents. |
| `POST /v1/query` | `{"question": "...", "top_k": 8, "document_ids": [...]}` → answer, citations and sources. |
| `POST /v1/search` | The best matching chunks, without a model. |
| `GET /healthz`, `/readyz`, `/metrics` | Process alive; dependencies ready; Prometheus metrics. |

`/v1` and `/metrics` need `Authorization: Bearer <key>`. Every error is `application/problem+json` with a stable `code` and
the `request_id` that is also in the logs.

## Settings

Environment variables with the prefix `AGENTIC_RAG_`; [settings.py](agentic_rag/core/settings.py) has all of them with their
defaults and limits. A misspelt name stops the server. Any secret can come from a file: `AGENTIC_RAG_OPENAI_API_KEY_FILE`.

| Variable | Default | |
|---|---|---|
| `API_KEYS` | | One key, or two separated by a comma while you change them. |
| `VECTOR_STORE` | `milvus` | `milvus` (`MILVUS_URI`) or `qdrant` (`QDRANT_LOCATION`). |
| `REDIS_URL` | | The job queue and shared cache. Needed for more than one process. |
| `CHAT_MODEL` | `openai` | `openai` (`OPENAI_CHAT_MODEL`, default `gpt-5.4-mini`), or `crewai` for any provider it supports: `CREWAI_LLM_MODEL=anthropic/...`, `ollama/...` |
| `EMBEDDER` | `openai` | `openai`, `fastembed` (local and free), or `crewai`. Changing it needs a new collection. |
| `ANSWER_PIPELINE` | `direct` | `direct` or `crewai`. |
| `USE_RERANKER` | `false` | A small local reranker. It understands English only. |

## System design

**What it does.** Upload, list and delete documents; search; answer with citations. **Not included:** user accounts and
permissions (whoever has the key sees every document), OCR of scanned pages, chat history.

**Targets.** 99.9% availability (under 9 hours a year); 95% of answers within 30 seconds; an upload searchable within a minute;
no document lost once its job succeeded.

**Load it is sized for** (assumption: 1,000 people with 20 questions a day, 10,000 documents):

| | Calculation | Result |
|---|---|---|
| Questions | 20,000 a day / 86,400 s, peak 5 times the average | 0.23 per second, 1.2 at peak |
| Answers at once | 1.2 per second × 14 s for each crew | 17 at peak; one server allows 16, three run |
| Chunks | 10,000 documents × 50 | 500,000 |
| Storage | 500,000 × (6 KB vector + 2 KB text and index) | 4 GB, plus copies |
| Memory for the vector index | 500,000 × 6.4 KB | 3.2 GB |

```
            ┌────────► API ×3 ────────► OpenAI or another model
client ─► load balancer   │  └──────────► Milvus or Qdrant ◄──────┐
                          ▼                                       │
                        Redis: job queue, uploads, cache ─────► worker ×2
```

| Question | Answer |
|---|---|
| **What if a process or zone fails?** | The API and workers keep no state. Kubernetes runs three and two of them, spreads the API over zones and keeps two API servers up during maintenance. A job whose worker dies goes to another worker. Milvus and Redis have to be run as clusters with failover; the Compose file has one of each and is for one machine. |
| **How does the database grow?** | One Milvus server holds this load. Then: more memory, then Milvus query-node replicas for more searches, then sharding by document id. Listing stops at 16,000 documents per collection. |
| **What is cached?** | Answers for an hour and question embeddings for a day, in Redis. The version of the index is part of an answer's key, so an upload or deletion takes effect at once. |
| **What is asynchronous?** | Uploads. They are checked, stored and queued; temporary failures are tried three times. |
| **What if a dependency is slow or down?** | Every call has a time limit and every request a deadline. Too many requests get `503` with `Retry-After`, which the SDK respects. A failing Redis turns the cache off and refuses uploads; questions still work, but `/readyz` reports it. |
| **How do you notice problems?** | JSON logs with request ids, metrics for latency, errors, queue length, dependencies and model tokens, and six alerts in [alerts.yaml](deploy/alerts.yaml). |
| **How is it released?** | Rolling: a new server has to be ready before an old one stops, and a stopping server first leaves the load balancer. Roll back with `kubectl rollout undo`. |
| **How is it backed up?** | Keep the original files: the index can be rebuilt from them. Back up Milvus daily to lose at most a day of uploads. |

**Trade-offs.** The crew is slower and dearer than one call, for answers whose every fact was checked. Uploads wait in Redis,
which is simple but limits them to its memory (25 MB each). Documents are untrusted: their text is escaped, models are told
never to follow it, and quotes are checked by code, but no such defence is complete.

## Development

```bash
uv sync --extra local
uv run ruff check agentic_rag && uv run mypy && uv run lint-imports
```

CI also starts the whole Compose system and sends a real document through it.
