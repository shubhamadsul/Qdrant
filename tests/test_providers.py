"""Basic tests for provider selection and configuration errors.

No network access needed: the factories are tested with constructed
Settings objects and monkeypatched environment variables.
"""

import pytest

from config import Settings, get_settings
from providers import (
    ConfigError,
    OllamaChat,
    OllamaEmbedding,
    OpenAICompatibleChat,
    OpenAICompatibleEmbedding,
    build_chat_provider,
    build_embedding_provider,
)
from ingest_pdfs import check_dimension


def make_settings(**overrides) -> Settings:
    """Settings with sane defaults, overridden per test."""
    base = dict(
        embedding_provider="local",
        embedding_base_url="http://localhost:11434",
        embedding_api_key=None,
        embedding_model="qwen3-embedding:0.6b",
        chat_provider="local",
        chat_base_url="http://localhost:11434",
        chat_api_key=None,
        chat_model="qwen3:0.6b",
        qdrant_url="http://localhost:6333",
        qdrant_api_key=None,
        collection="pdfs_test",
        graph_enabled=False,
        neo4j_url="neo4j://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="password",
        pdf_dir="pdfs",
        chunk_size=900,
        chunk_overlap=150,
        min_chunk_chars=40,
        default_source_type="regulatory",
        default_document_version="v1.0",
    )
    base.update(overrides)
    return Settings(**base)


# ---------------------------------------------------------------- selection

def test_local_embedding_provider():
    p = build_embedding_provider(make_settings())
    assert isinstance(p, OllamaEmbedding)
    assert p.model == "qwen3-embedding:0.6b"


def test_api_embedding_provider():
    p = build_embedding_provider(make_settings(
        embedding_provider="api",
        embedding_base_url="https://api.example.com",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-3-small",
    ))
    assert isinstance(p, OpenAICompatibleEmbedding)
    assert p.model == "text-embedding-3-small"


def test_local_chat_provider():
    p = build_chat_provider(make_settings())
    assert isinstance(p, OllamaChat)
    assert p.model == "qwen3:0.6b"


def test_api_chat_provider():
    p = build_chat_provider(make_settings(
        chat_provider="api",
        chat_base_url="https://api.example.com",
        chat_api_key="sk-test",
        chat_model="gpt-4o-mini",
    ))
    assert isinstance(p, OpenAICompatibleChat)
    assert p.model == "gpt-4o-mini"


def test_providers_selected_independently():
    """Embeddings and chat providers are configured separately."""
    emb = build_embedding_provider(make_settings(
        embedding_provider="api", chat_provider="local"))
    chat = build_chat_provider(make_settings(
        embedding_provider="local", chat_provider="api"))
    assert isinstance(emb, OpenAICompatibleEmbedding)
    assert isinstance(chat, OpenAICompatibleChat)


# ---------------------------------------------------------------- config errors

def test_invalid_embedding_provider():
    with pytest.raises(ConfigError, match="EMBEDDING_PROVIDER"):
        build_embedding_provider(make_settings(embedding_provider="gemini"))


def test_invalid_chat_provider():
    with pytest.raises(ConfigError, match="CHAT_PROVIDER"):
        build_chat_provider(make_settings(chat_provider="huggingface"))


def test_api_provider_requires_base_url():
    with pytest.raises(ConfigError, match="EMBEDDING_BASE_URL"):
        build_embedding_provider(make_settings(
            embedding_provider="api", embedding_base_url=""))
    with pytest.raises(ConfigError, match="CHAT_BASE_URL"):
        build_chat_provider(make_settings(chat_provider="api",
                                          chat_base_url=""))


# ---------------------------------------------------------------- env wiring

def test_env_defaults(monkeypatch):
    for var in ("EMBEDDING_PROVIDER", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL",
                "CHAT_PROVIDER", "CHAT_BASE_URL", "CHAT_MODEL",
                "QDRANT_COLLECTION", "OLLAMA_URL", "EMBED_MODEL", "RAG_MODEL"):
        monkeypatch.delenv(var, raising=False)
    s = get_settings()
    assert s.embedding_provider == "local"
    assert s.chat_provider == "local"
    assert s.embedding_model == "qwen3-embedding:0.6b"
    assert s.chat_model == "qwen3:0.6b"
    # one collection per embedding model
    assert s.collection == "pdfs_qwen3_embedding_0_6b"


def test_env_overrides(monkeypatch):
    # .env may set QDRANT_COLLECTION on a dev machine — make the test hermetic
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "api")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("EMBEDDING_MODEL", "my-embed:v2")
    monkeypatch.setenv("CHAT_PROVIDER", "api")
    monkeypatch.setenv("CHAT_MODEL", "my-chat:v1")
    s = get_settings()
    assert s.embedding_provider == "api"
    assert s.embedding_api_key == "sk-x"
    assert s.embedding_base_url == "https://api.example.com"
    assert s.chat_provider == "api"
    assert s.chat_model == "my-chat:v1"
    assert s.collection == "pdfs_my_embed_v2"


def test_collection_override(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION", "my_collection")
    assert get_settings().collection == "my_collection"


def test_legacy_fallbacks(monkeypatch):
    for var in ("EMBEDDING_MODEL", "CHAT_MODEL", "EMBEDDING_BASE_URL",
                "CHAT_BASE_URL", "QDRANT_COLLECTION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://myhost:11434")
    monkeypatch.setenv("EMBED_MODEL", "legacy-embed")
    monkeypatch.setenv("RAG_MODEL", "legacy-chat")
    s = get_settings()
    assert s.embedding_base_url == "http://myhost:11434"
    assert s.chat_base_url == "http://myhost:11434"
    assert s.embedding_model == "legacy-embed"
    assert s.chat_model == "legacy-chat"
    assert s.collection == "pdfs_legacy_embed"


# ---------------------------------------------------------------- graphrag config

def test_graph_defaults_off(monkeypatch):
    for var in ("GRAPH_ENABLED", "NEO4J_URL", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    s = get_settings()
    assert s.graph_enabled is False
    assert s.neo4j_url == "neo4j://localhost:7687"
    assert s.neo4j_user == "neo4j"
    assert s.neo4j_password == "password"


def test_graph_enabled_env(monkeypatch):
    monkeypatch.setenv("GRAPH_ENABLED", "true")
    monkeypatch.setenv("NEO4J_URL", "neo4j://myhost:7687")
    monkeypatch.setenv("NEO4J_USER", "graphuser")
    monkeypatch.setenv("NEO4J_PASSWORD", "secret")
    s = get_settings()
    assert s.graph_enabled is True
    assert s.neo4j_url == "neo4j://myhost:7687"
    assert s.neo4j_user == "graphuser"
    assert s.neo4j_password == "secret"


# ---------------------------------------------------------------- dimension check

def test_dimension_match_no_error():
    check_dimension(1024, 1024, "pdfs_test", "model-x")  # must not raise


def test_dimension_mismatch_raises_clear_error():
    with pytest.raises(ValueError, match="re-indexing"):
        check_dimension(768, 1024, "pdfs_test", "model-x")