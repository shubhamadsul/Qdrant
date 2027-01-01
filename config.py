"""Shared configuration for the PDF -> Qdrant pipeline.

Everything is configured through environment variables (or a .env file in
the project root) — switching model providers needs no code changes.

Embeddings:
    EMBEDDING_PROVIDER  local | api          (default: local)
    EMBEDDING_BASE_URL  Ollama or API root   (default: http://localhost:11434)
    EMBEDDING_API_KEY   optional bearer key for 'api' providers
    EMBEDDING_MODEL     model identifier     (default: qwen3-embedding:0.6b)

Chat (RAG answers):
    CHAT_PROVIDER       local | api          (default: local)
    CHAT_BASE_URL       Ollama or API root   (default: http://localhost:11434)
    CHAT_API_KEY        optional bearer key for 'api' providers
    CHAT_MODEL          model identifier     (default: qwen3:0.6b)

Qdrant:
    QDRANT_URL          (default: http://localhost:6333)
    QDRANT_API_KEY      optional
    QDRANT_COLLECTION   optional override; by default one collection per
                        embedding model, named pdfs_<model-slug>

Neo4j GraphRAG (optional layer, off by default):
    GRAPH_ENABLED       true | false (default: false)
    NEO4J_URL           (default: neo4j://localhost:7687)
    NEO4J_USER          (default: neo4j)
    NEO4J_PASSWORD      (default: password)

Legacy fallbacks (still honored if the new names are unset):
    OLLAMA_URL -> both base URLs, EMBED_MODEL -> EMBEDDING_MODEL,
    RAG_MODEL -> CHAT_MODEL.
"""

import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # reads .env from the project root, if present


def _slug(model: str) -> str:
    """Filesystem/collection-safe form of a model id, e.g. 'qwen3:0.6b'."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", model).strip("_").lower()


@dataclass(frozen=True)
class Settings:
    # embeddings
    embedding_provider: str
    embedding_base_url: str
    embedding_api_key: str | None
    embedding_model: str
    # chat
    chat_provider: str
    chat_base_url: str
    chat_api_key: str | None
    chat_model: str
    # qdrant
    qdrant_url: str
    qdrant_api_key: str | None
    collection: str
    # neo4j graphrag (optional)
    graph_enabled: bool
    neo4j_url: str
    neo4j_user: str
    neo4j_password: str
    # pipeline knobs
    pdf_dir: str
    chunk_size: int
    chunk_overlap: int
    min_chunk_chars: int
    default_source_type: str
    default_document_version: str


def get_settings() -> Settings:
    """Read configuration from the environment. Called per run so tests
    (and .env edits) take effect without reloading modules."""
    legacy_ollama = os.environ.get("OLLAMA_URL", "http://localhost:11434")

    embedding_model = (os.environ.get("EMBEDDING_MODEL")
                       or os.environ.get("EMBED_MODEL")
                       or "qwen3-embedding:0.6b")
    chat_model = (os.environ.get("CHAT_MODEL")
                  or os.environ.get("RAG_MODEL")
                  or "qwen3:0.6b")

    collection = os.environ.get("QDRANT_COLLECTION") or f"pdfs_{_slug(embedding_model)}"

    return Settings(
        embedding_provider=os.environ.get("EMBEDDING_PROVIDER", "local").lower(),
        embedding_base_url=os.environ.get("EMBEDDING_BASE_URL")
                          or os.environ.get("EMBEDDING_URL")
                          or legacy_ollama,
        embedding_api_key=os.environ.get("EMBEDDING_API_KEY") or None,
        embedding_model=embedding_model,

        chat_provider=os.environ.get("CHAT_PROVIDER", "local").lower(),
        chat_base_url=os.environ.get("CHAT_BASE_URL")
                      or os.environ.get("CHAT_URL")
                      or legacy_ollama,
        chat_api_key=os.environ.get("CHAT_API_KEY") or None,
        chat_model=chat_model,

        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        qdrant_api_key=os.environ.get("QDRANT_API_KEY") or None,
        collection=collection,

        graph_enabled=os.environ.get("GRAPH_ENABLED", "false").strip().lower()
                      in ("1", "true", "yes", "on"),
        neo4j_url=os.environ.get("NEO4J_URL", "neo4j://localhost:7687"),
        neo4j_user=os.environ.get("NEO4J_USER", "neo4j"),
        neo4j_password=os.environ.get("NEO4J_PASSWORD", "password"),

        pdf_dir=os.environ.get("PDF_DIR", "pdfs"),
        chunk_size=int(os.environ.get("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "150")),
        min_chunk_chars=int(os.environ.get("CHUNK_MIN_CHARS", "40")),
        default_source_type=os.environ.get("DEFAULT_SOURCE_TYPE", "regulatory"),
        default_document_version=os.environ.get("DEFAULT_DOCUMENT_VERSION", "v1.0"),
    )


# --- module-level constants kept for backwards compatibility ---
_settings = get_settings()

OLLAMA_URL = _settings.embedding_base_url
EMBED_MODEL = _settings.embedding_model
RAG_MODEL = _settings.chat_model
QDRANT_URL = _settings.qdrant_url
QDRANT_API_KEY = _settings.qdrant_api_key
COLLECTION = _settings.collection
DISTANCE = "COSINE"
GRAPH_ENABLED = _settings.graph_enabled
NEO4J_URL = _settings.neo4j_url
NEO4J_USER = _settings.neo4j_user
NEO4J_PASSWORD = _settings.neo4j_password
PDF_DIR = _settings.pdf_dir
CHUNK_SIZE = _settings.chunk_size
CHUNK_OVERLAP = _settings.chunk_overlap
MIN_CHUNK_CHARS = _settings.min_chunk_chars
DEFAULT_SOURCE_TYPE = _settings.default_source_type
DEFAULT_DOCUMENT_VERSION = _settings.default_document_version