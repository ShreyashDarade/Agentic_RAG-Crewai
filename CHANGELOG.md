# Changelog

## 0.2.0

The code is reorganised and built on frameworks instead of its own implementations. **Existing collections cannot be used:**
set a new collection name and upload the documents again.

### New
- Answers come from a CrewAI Flow whose guardrails check every quote and citation.
- Uploads are indexed by background workers. `POST /v1/documents` answers `202` with a job instead of `201`.
- Answers and question embeddings are cached. PowerPoint and Excel files are supported.
- Local, free embedding and reranking with FastEmbed; Milvus Lite on Windows.
- Kubernetes manifests and Prometheus alerts.

### Changed
- `Client.http(url)` is now `Client(url)`.
- The HTTP metrics have new labels: `handler`, `method` and `status`.
- The default model is `gpt-5.4-mini`.
- Python 3.12 or newer is required: a library that reads HTML has no security fix for 3.11.
- Renamed settings: `RERANKER` and `USE_RERANKER` are one switch, `USE_RERANKER`; `PIPELINE_MAX_TOKENS` is
  `MAX_ANSWER_TOKENS`; `CREWAI_MAX_CONTEXT_CHARS` is `MAX_CONTEXT_CHARS`.

### Removed
- Chroma (it has no keyword search outside its cloud), `Client.embedded`, plug-ins, the evaluation commands and the testing
  package, and the settings `LEXICAL_INDEX`, `USE_LEXICAL`, `CHUNKER`, `PARSERS`, `PLUGINS` and `CHROMA_*`.
- PyMuPDF, whose AGPL licence does not fit this project's MIT licence.

### Replaced by a library
| Was written here | Now |
|---|---|
| BM25 index, its rebuild at start-up, rank fusion | hybrid search in Milvus and Qdrant |
| Chunker | LangChain text splitters |
| PDF, Word and HTML parsers | pypdfium2, MarkItDown |
| Bridge between CrewAI and the model, JSON clean-up | CrewAI `LLM` and structured output |
| Thread pools, blocking client loop | native async clients, AnyIO |
| Retry loop | Tenacity |
| Request ids, JSON logs, HTTP metrics | asgi-correlation-id, structlog, prometheus-fastapi-instrumentator |
| Command line | Typer |
