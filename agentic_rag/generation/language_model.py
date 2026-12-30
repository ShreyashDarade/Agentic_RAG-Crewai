"""The language model: CrewAI's ``LLM``, which talks to OpenAI, Anthropic, Gemini, Azure, Bedrock, Ollama, vLLM and
other OpenAI-compatible servers."""

from __future__ import annotations

from typing import Any

from crewai import LLM, BaseLLM

from agentic_rag.core.errors import ConfigurationError
from agentic_rag.core.settings import Settings

__all__ = ["create_language_model"]


def create_language_model(settings: Settings) -> BaseLLM:
    return _crewai_llm(settings) if settings.chat_model == "crewai" else _openai_llm(settings)


def _openai_llm(settings: Settings) -> BaseLLM:
    """The OpenAI API, or a server that speaks it when ``AGENTIC_RAG_OPENAI_BASE_URL`` is set."""
    if settings.openai_api_key is None:
        raise ConfigurationError("AGENTIC_RAG_OPENAI_API_KEY is required for the openai chat model")
    return LLM(
        model=settings.openai_chat_model,
        provider="openai",
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        timeout=settings.openai_timeout_seconds,
        max_completion_tokens=settings.max_answer_tokens,
        temperature=0,
        max_retries=1,
    )


def _crewai_llm(settings: Settings) -> BaseLLM:
    """Any provider, by CrewAI's prefixed name, for example ``anthropic/<model>`` or ``ollama/<model>``."""
    if not settings.crewai_llm_model:
        raise ConfigurationError("AGENTIC_RAG_CREWAI_LLM_MODEL is required for the crewai chat model")
    options: dict[str, Any] = {}
    if settings.crewai_llm_api_key:
        options["api_key"] = settings.crewai_llm_api_key.get_secret_value()
    if settings.crewai_llm_base_url:
        options["base_url"] = settings.crewai_llm_base_url
    try:
        return LLM(
            model=settings.crewai_llm_model,
            timeout=settings.crewai_provider_timeout_seconds,
            max_tokens=settings.max_answer_tokens,
            temperature=0,
            max_retries=1,
            **options,
        )
    except ImportError as exc:
        raise ConfigurationError(
            "this model needs an optional CrewAI provider package, for example crewai[anthropic] or crewai[litellm]"
        ) from exc
 