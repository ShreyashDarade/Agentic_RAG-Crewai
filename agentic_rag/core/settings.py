"""Every setting, read from ``AGENTIC_RAG_*`` environment variables and checked at start-up.

An unknown variable is an error, so a typo cannot be ignored silently. Errors name the variable, never its value.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, NoDecode, PydanticBaseSettingsSource, SettingsConfigDict

from agentic_rag.core.errors import ConfigurationError

__all__ = ["ENV_PREFIX", "Settings", "load_settings"]

ENV_PREFIX = "AGENTIC_RAG_"
#: Read by the client SDK, not by the server, which accepts and ignores it so that one environment can hold both.
_CLIENT_VARIABLES = frozenset({"AGENTIC_RAG_API_KEY"})

CsvList = Annotated[list[str], NoDecode]


class _SecretFiles(PydanticBaseSettingsSource):
    """``AGENTIC_RAG_<SECRET>_FILE`` names a file that holds the secret, the convention for mounted secrets."""

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        variable = f"{ENV_PREFIX}{field_name.upper()}_FILE"
        path = os.environ.get(variable) if "SecretStr" in str(field.annotation) else None
        if path is None:
            return None, field_name, False
        if f"{ENV_PREFIX}{field_name.upper()}" in os.environ:
            raise ConfigurationError(f"set {ENV_PREFIX}{field_name.upper()} or {variable}, not both")
        try:
            return Path(path).read_text(encoding="utf-8").strip(), field_name, False
        except (OSError, UnicodeDecodeError):
            raise ConfigurationError(f"{variable} names a file that could not be read") from None

    def __call__(self) -> dict[str, Any]:
        found = {name: self.get_field_value(field, name)[0] for name, field in self.settings_cls.model_fields.items()}
        return {name: value for name, value in found.items() if value is not None}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix=ENV_PREFIX, extra="forbid", frozen=True)

    # -- security --------------------------------------------------------------------------------
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list, max_length=2)
    cors_allow_origins: CsvList = Field(default_factory=list)
    allow_unauthenticated: bool = False  # local development only; the server logs a warning

    # -- components ----------------------------------------------------------------------------------
    vector_store: Literal["milvus", "qdrant"] = "milvus"
    embedder: Literal["openai", "fastembed", "crewai"] = "openai"  # fastembed runs locally and is free
    chat_model: Literal["openai", "crewai"] = "openai"  # crewai: any provider CrewAI supports
    use_reranker: bool = False  # a local FastEmbed cross-encoder
    answer_pipeline: Literal["direct", "crewai"] = "direct"  # one model call, or a crew of four agents

    # -- Redis: the job queue and the shared cache. Without it both live in this process ---------------
    redis_url: SecretStr | None = None
    answer_cache_seconds: int = Field(default=3600, ge=0)  # 0 turns the answer cache off
    embedding_cache_seconds: int = Field(default=86400, ge=0)

    # -- Milvus ----------------------------------------------------------------------------------
    milvus_uri: str | None = None  # http(s)://host:19530, or a file ending in .db for Milvus Lite
    milvus_token: SecretStr | None = None
    milvus_collection: str = Field(default="documents", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,254}$")
    hnsw_m: int = Field(default=32, ge=4, le=64)
    hnsw_ef_construction: int = Field(default=200, ge=8, le=1024)
    search_ef: int = Field(default=64, ge=1, le=4096)
    consistency_level: Literal["Strong", "Session", "Bounded", "Eventually"] = "Strong"

    # -- Qdrant ----------------------------------------------------------------------------------
    qdrant_location: str | None = None  # ":memory:", a directory, or http(s)://host:port
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = Field(default="documents", pattern=r"^[A-Za-z0-9_-]{1,255}$")

    # -- CrewAI ----------------------------------------------------------------------------------
    crewai_llm_model: str | None = None  # with the provider's prefix, e.g. "anthropic/<model>", "ollama/<model>"
    crewai_llm_api_key: SecretStr | None = None
    crewai_llm_base_url: str | None = None
    crewai_embedder_provider: str | None = None  # a CrewAI embedding provider name, e.g. "openai", "cohere", "ollama"
    crewai_embedder_model: str | None = None
    crewai_embedder_api_key: SecretStr | None = None
    crewai_embedder_base_url: str | None = None
    crewai_embedder_options: str = "{}"  # extra provider options as JSON (non-secret)
    crewai_max_iter: int = Field(default=6, ge=1, le=20)  # model calls each agent may make for a task
    crewai_max_revisions: int = Field(default=1, ge=0, le=3)  # drafts the reviewer may send back
    crewai_max_seconds: int = Field(default=40, ge=1, le=300)
    crewai_max_concurrent: int = Field(default=16, ge=1, le=64)
    crewai_provider_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    crewai_search_budget: int = Field(default=4, ge=1, le=20)

    # -- OpenAI ----------------------------------------------------------------------------------
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = Field(default=1536, ge=8, le=4096)
    openai_chat_model: str = "gpt-5.4-mini"

    # -- local models (downloaded from Hugging Face on first use) ------------------------------------
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # -- chunking ----------------------------------------------------------------------------------
    chunk_max_chars: int = Field(default=1500, ge=100, le=20000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=5000)
    pdf_max_pages: int = Field(default=500, ge=1, le=10000)

    # -- limits (bounds on everything attacker- or accident-controlled) ----------------------------
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024, le=512 * 1024 * 1024)
    max_question_chars: int = Field(default=4000, ge=1, le=4000)
    max_top_k: int = Field(default=50, ge=1, le=50)
    max_page_size: int = Field(default=100, ge=1, le=200)
    max_chunks_per_document: int = Field(default=5000, ge=1, le=100_000)
    embed_batch_size: int = Field(default=64, ge=1, le=2048)
    max_concurrent_embed_batches: int = Field(default=4, ge=1, le=64)
    max_concurrent_ingests: int = Field(default=4, ge=1, le=64)
    request_deadline_seconds: float = Field(default=55.0, gt=0, le=600)
    ingest_deadline_seconds: float = Field(default=300.0, gt=0, le=3600)  # for each attempt of a job
    health_check_timeout_seconds: float = Field(default=2.0, gt=0, le=30)
    store_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    max_inflight_requests: int = Field(default=64, ge=1, le=10_000)
    shutdown_drain_seconds: float = Field(default=3.0, ge=0, le=60)
    log_json: bool = True

    # -- retrieval ---------------------------------------------------------------------------------
    default_top_k: int = Field(default=8, ge=1, le=50)
    candidate_pool: int = Field(default=40, ge=1, le=500)
    rrf_k: int = Field(default=60, ge=1, le=1000)  # Milvus only: Qdrant's fusion constant is fixed
    max_context_chars: int = Field(default=12000, ge=1000, le=200_000)  # retrieved text shown to the model
    max_answer_tokens: int = Field(default=700, ge=16, le=8192)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("api_keys", "cors_allow_origins", mode="before")
    @classmethod
    def _split_commas(cls, value: object) -> object:
        return [part.strip() for part in value.split(",") if part.strip()] if isinstance(value, str) else value

    @field_validator("api_keys")
    @classmethod
    def _check_key_length(cls, keys: list[SecretStr]) -> list[SecretStr]:
        if any(len(key.get_secret_value()) < 16 for key in keys):
            raise ValueError("each API key must be at least 16 characters")
        return keys

    @model_validator(mode="after")
    def _check_combinations(self) -> Settings:
        if self.chunk_overlap_chars >= self.chunk_max_chars // 2:
            raise ValueError("CHUNK_OVERLAP_CHARS must be less than half of CHUNK_MAX_CHARS")
        if self.crewai_max_seconds >= self.request_deadline_seconds:
            raise ValueError("CREWAI_MAX_SECONDS must be below REQUEST_DEADLINE_SECONDS")
        if self.allow_unauthenticated and self.api_keys:
            raise ValueError("ALLOW_UNAUTHENTICATED and API_KEYS are both set; choose one")
        needed = {
            "MILVUS_URI": self.vector_store == "milvus" and not self.milvus_uri,
            "QDRANT_LOCATION": self.vector_store == "qdrant" and not self.qdrant_location,
            "OPENAI_API_KEY": "openai" in (self.embedder, self.chat_model) and not self.openai_api_key,
            "CREWAI_LLM_MODEL": self.chat_model == "crewai" and not self.crewai_llm_model,
            "CREWAI_EMBEDDER_PROVIDER": self.embedder == "crewai" and not self.crewai_embedder_provider,
        }
        missing = [name for name, is_missing in needed.items() if is_missing]
        if missing:
            raise ValueError(f"the selected components also need {', '.join(ENV_PREFIX + name for name in missing)}")
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return init_settings, env_settings, _SecretFiles(settings_cls)


def load_settings() -> Settings:
    """Read the environment. Raises :class:`ConfigurationError` that names every problem."""
    known = {f"{ENV_PREFIX}{name.upper()}" for name in Settings.model_fields}
    known |= {f"{name}_FILE" for name in known} | _CLIENT_VARIABLES
    unknown = sorted(name for name in os.environ if name.upper().startswith(ENV_PREFIX) and name.upper() not in known)
    if unknown:
        raise ConfigurationError("unknown configuration variables: " + ", ".join(unknown))
    try:
        return Settings()
    except ValidationError as exc:
        problems = [
            f"{ENV_PREFIX}{error['loc'][0]}: ".upper() + error["msg"] if error["loc"] else error["msg"]
            for error in exc.errors(include_input=False, include_url=False)
        ]
        raise ConfigurationError("; ".join(problems).replace("Value error, ", "")) from None
 