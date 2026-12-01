"""LangChain model factories — the one place chat / embedding model objects are built.

The agent, ingestion, the RAGAS judge and the figure captioner all get their
models from here, so every component talks to the same providers through the
same LangChain interfaces (``BaseChatModel`` / ``Embeddings``).

Providers (chosen in .env, see config/settings.py):

  * chat:        ``groq`` (default) | ``openrouter`` | ``azure``
  * embeddings:  ``openrouter`` (default) | ``local`` | ``azure``   — Groq has no embeddings API

Groq and OpenRouter are both OpenAI-compatible, so they are plain ``ChatOpenAI`` /
``OpenAIEmbeddings`` objects pointed at a different ``base_url``. When the chat
provider is Groq and ``LLM_FALLBACK_ENABLED`` is on, the model is wrapped with
``.with_fallbacks([OpenRouter])``: a Groq free-tier 429 (or any other error)
is answered by OpenRouter on the same call instead of failing the request.
"""
from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

logger = logging.getLogger(__name__)

_OPENROUTER_HEADERS = {"HTTP-Referer": "https://github.com/research-rag", "X-Title": "Research RAG"}


def _require(value, name: str):
    if not value:
        raise ValueError(f"{name} is not set — add it to backend/.env (see .env.example)")
    return value


def _groq(settings, model: str, max_retries: int) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    kwargs = {}
    if settings.groq_reasoning_effort:
        kwargs["reasoning_effort"] = settings.groq_reasoning_effort
    return ChatOpenAI(
        base_url=settings.groq_base_url,
        api_key=_require(settings.groq_api_key, "GROQ_API_KEY"),
        model=model,
        timeout=settings.llm_timeout_seconds,
        max_retries=max_retries,
        temperature=0.0,
        **kwargs,
    )


def _openrouter(settings, model: str, max_retries: int) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=settings.openrouter_base_url,
        api_key=_require(settings.openrouter_api_key, "OPENROUTER_API_KEY"),
        model=model,
        timeout=settings.llm_timeout_seconds,
        max_retries=max_retries,
        temperature=0.0,
        default_headers=_OPENROUTER_HEADERS,
    )


def _azure(settings, max_retries: int) -> BaseChatModel:
    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(
        azure_endpoint=_require(settings.azure_openai_chat_endpoint, "AZURE_OPENAI_CHAT_ENDPOINT"),
        api_key=_require(settings.azure_openai_chat_api_key, "AZURE_OPENAI_CHAT_API_KEY"),
        api_version=settings.azure_openai_chat_api_version,
        azure_deployment=_require(settings.azure_openai_chat_deployment, "AZURE_OPENAI_CHAT_DEPLOYMENT"),
        timeout=settings.llm_timeout_seconds,
        max_retries=max_retries,
        temperature=0.0,
        validate_base_url=False,
    )


def build_chat_model(settings, *, max_retries: int = 0, fast: bool = False, fallback: bool = True) -> BaseChatModel | Runnable:
    """The configured chat model. ``max_retries=0`` by default: LLMClient owns the retry policy.

    ``fast=True`` selects the small model used for cheap agent steps (Groq only;
    the other providers have a single model and return it for both roles).
    ``fallback=False`` returns the bare model — for callers such as RAGAS that need
    a real ``BaseChatModel`` rather than a ``RunnableWithFallbacks``.
    """
    provider = settings.llm_provider
    if provider == "azure":
        return _azure(settings, max_retries)
    if provider == "openrouter":
        return _openrouter(settings, settings.openrouter_chat_model, max_retries)

    model_name = settings.groq_fast_model if fast else settings.groq_chat_model
    primary = _groq(settings, model_name, max_retries)
    if fallback and settings.llm_fallback_enabled and settings.openrouter_api_key:
        fallback = _openrouter(settings, settings.openrouter_fallback_model, max_retries)
        logger.info(f"Chat model: groq/{model_name} -> fallback openrouter/{settings.openrouter_fallback_model}")
        return primary.with_fallbacks([fallback])
    logger.info(f"Chat model: groq/{model_name} (no fallback)")
    return primary


class LocalSentenceTransformerEmbeddings(Embeddings):
    """sentence-transformers on CPU — free and unlimited; the model downloads once (~130 MB)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(list(texts), normalize_embeddings=True, batch_size=32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embeddings(settings) -> Embeddings:
    """The configured embedding model (OpenRouter by default; local or Azure optional)."""
    if settings.embedding_provider == "local":
        logger.info(f"Embeddings: local sentence-transformers {settings.local_embedding_model}")
        return LocalSentenceTransformerEmbeddings(settings.local_embedding_model)
    if settings.embedding_provider == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=_require(settings.azure_openai_embedding_endpoint, "AZURE_OPENAI_EMBEDDING_ENDPOINT"),
            api_key=_require(settings.azure_openai_embedding_api_key, "AZURE_OPENAI_EMBEDDING_API_KEY"),
            api_version=settings.azure_openai_embedding_api_version,
            azure_deployment=_require(settings.azure_openai_embedding_deployment, "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        base_url=settings.openrouter_base_url,
        api_key=_require(settings.openrouter_api_key, "OPENROUTER_API_KEY"),
        model=settings.openrouter_embedding_model,
        # OpenAI-only behaviour: LangChain would tokenize with tiktoken and send token
        # IDs, which non-OpenAI models reject. Send plain strings instead.
        check_embedding_ctx_length=False,
        default_headers=_OPENROUTER_HEADERS,
        max_retries=6,          # free embedding endpoints rate-limit; the SDK backs off on 429
        timeout=60,
    )


def build_vision_model(api_base: str, api_key: str, model_name: str, timeout: float = 120.0) -> BaseChatModel:
    """Any OpenAI-compatible vision endpoint (Ollama / vLLM serving Qwen2.5-VL by default)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(base_url=api_base, api_key=api_key, model=model_name, timeout=timeout,
                      max_retries=0, temperature=0.0, max_tokens=300)
