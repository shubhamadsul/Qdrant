"""Model provider abstraction: local (Ollama) or any OpenAI-compatible API.

Two small interfaces — EmbeddingProvider and ChatProvider — each with two
implementations selected by environment variables (see config.py):

    EMBEDDING_PROVIDER=local|api   CHAT_PROVIDER=local|api

* local : an Ollama server (models pulled with `ollama pull <model>`)
* api   : any OpenAI-compatible REST API (OpenAI, OpenRouter, Together,
          vLLM, LM Studio, ...) using /v1/embeddings and /v1/chat/completions

Switching providers or models requires only .env changes — no code edits.
"""

from abc import ABC, abstractmethod

import requests


class ConfigError(ValueError):
    """Raised for invalid provider configuration (bad value, missing URL...)."""


class EmbeddingProvider(ABC):
    """Embeds lists of texts into vectors."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text, in order."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier (used for collection naming and errors)."""


class ChatProvider(ABC):
    """Generates a chat completion from a system prompt and a user message."""

    @abstractmethod
    def chat(self, system: str, user: str) -> str:
        """Return the assistant's reply text."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier (used in errors and logging)."""


# ---------------------------------------------------------------- local (Ollama)

class OllamaEmbedding(EmbeddingProvider):
    def __init__(self, base_url: str, model: str, api_key: str | None = None):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        resp = requests.post(
            f"{self._base_url}/api/embed",
            json={"model": self._model, "input": texts},
            headers=headers,
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]


class OllamaChat(ChatProvider):
    def __init__(self, base_url: str, model: str, api_key: str | None = None):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key

    @property
    def model(self) -> str:
        return self._model

    def chat(self, system: str, user: str) -> str:
        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        resp = requests.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            headers=headers,
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


# ---------------------------------------------------------------- api (OpenAI-compatible)

class OpenAICompatibleEmbedding(EmbeddingProvider):
    """Works with any /v1/embeddings endpoint (OpenAI, OpenRouter, Together...)."""

    def __init__(self, base_url: str, model: str, api_key: str | None):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = requests.post(
            f"{self._base_url}/v1/embeddings",
            json={"model": self._model, "input": texts},
            headers=self._headers(),
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        # Preserve input order regardless of the API's ordering.
        data = sorted(data, key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data]

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers


class OpenAICompatibleChat(ChatProvider):
    """Works with any /v1/chat/completions endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str | None):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key

    @property
    def model(self) -> str:
        return self._model

    def chat(self, system: str, user: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        resp = requests.post(
            f"{self._base_url}/v1/chat/completions",
            json={
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            headers=headers,
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------- factories

VALID_PROVIDERS = {"local", "api"}


def _require(value: str | None, var: str) -> str:
    if not value:
        raise ConfigError(f"{var} is required for provider 'api' — set it in .env")
    return value


def build_embedding_provider(settings) -> EmbeddingProvider:
    """Create the embedding provider described by a Settings object."""
    provider = settings.embedding_provider
    if provider not in VALID_PROVIDERS:
        raise ConfigError(
            f"EMBEDDING_PROVIDER must be one of {sorted(VALID_PROVIDERS)}, "
            f"got {provider!r}")
    if provider == "local":
        return OllamaEmbedding(settings.embedding_base_url,
                               settings.embedding_model,
                               settings.embedding_api_key)
    # api
    base = _require(settings.embedding_base_url, "EMBEDDING_BASE_URL")
    return OpenAICompatibleEmbedding(base, settings.embedding_model,
                                     settings.embedding_api_key)


def build_chat_provider(settings) -> ChatProvider:
    """Create the chat provider described by a Settings object."""
    provider = settings.chat_provider
    if provider not in VALID_PROVIDERS:
        raise ConfigError(
            f"CHAT_PROVIDER must be one of {sorted(VALID_PROVIDERS)}, "
            f"got {provider!r}")
    if provider == "local":
        return OllamaChat(settings.chat_base_url, settings.chat_model,
                          settings.chat_api_key)
    base = _require(settings.chat_base_url, "CHAT_BASE_URL")
    return OpenAICompatibleChat(base, settings.chat_model, settings.chat_api_key)