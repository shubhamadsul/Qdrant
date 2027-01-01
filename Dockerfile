# PDF -> Qdrant RAG application image.
# Qdrant runs EXTERNALLY — configure with QDRANT_URL / QDRANT_API_KEY.
# No model weights or secrets are baked in: in 'local' mode the image
# talks to your model server (e.g. Ollama) via EMBEDDING_BASE_URL /
# CHAT_BASE_URL; in 'api' mode it calls the provider's REST API with
# EMBEDDING_API_KEY / CHAT_API_KEY supplied at runtime.
FROM python:3.12-slim

# Non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code (see .dockerignore for what is excluded)
COPY config.py providers.py ingest_pdfs.py search_pdfs.py watch_pdfs.py \
     graphrag.py ui.html queries.txt ./
COPY tests ./tests

USER appuser

# Mount your documents here (and optionally a persistent manifest):
#   docker run -v ./pdfs:/app/pdfs -v qdrant_rag_manifest:/app ...
VOLUME ["/app/pdfs"]

ENV PYTHONUNBUFFERED=1

# Default: keep the collection fresh by watching for new PDFs.
# Override for one-off runs, e.g.:
#   docker run --rm -e QDRANT_URL=... pdf-rag python search_pdfs.py "query"
CMD ["python", "watch_pdfs.py"]