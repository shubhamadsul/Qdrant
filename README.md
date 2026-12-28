# PDF → Qdrant Vector Store (qwen3-embedding:0.6b)

Semantic search over PDF documents. PDFs are chunked, embedded with
`qwen3-embedding:0.6b` via Ollama, and stored in a Qdrant collection.
Search from the command line, a query file, or a browser UI.

## Stack

- **Qdrant** — Docker container `qdrant-Unstructured` at `http://localhost:6333`,
  data persisted in the `qdrant_pdf_storage` volume, API-key protected.
  Auto-restarts with `restart: unless-stopped`; defined in `docker-compose.yml`.
- **Ollama** — local embedding server at `http://localhost:11434`, model
  `qwen3-embedding:0.6b` (1024-dim vectors, cosine distance).
- **RAG answers** — a local chat model (`qwen3:0.6b`, configurable via
  `RAG_MODEL` / the UI's "Answer model" field) synthesizes a direct answer
  from the retrieved chunks; the chunks are shown alongside as evidence.

## Quick start

```bash
# 1. Qdrant
cp .env.example .env        # then set QDRANT_API_KEY to a real secret
docker compose up -d

# 2. Embeddings
ollama pull qwen3-embedding:0.6b

# 3. Python deps
pip install -r requirements.txt

# 4. Ingest your PDFs (put them in pdfs/ first)
python ingest_pdfs.py

# 5. Search
python search_pdfs.py "your question"
```

## Usage

1. Put PDF files into `pdfs/`.
2. Ingest (incremental — only new or changed files are embedded):

   ```
   python ingest_pdfs.py            # uses ./pdfs
   python ingest_pdfs.py some/folder --source-type research_paper --document-version v2.1
   ```

   **Or let the watcher do it automatically** — drop PDFs into `pdfs/` and
   the full pipeline runs by itself:

   ```
   python watch_pdfs.py             # watches ./pdfs, triggers ingest on new/changed PDFs
   ```

   The watcher debounces multi-step file copies, runs an initial pass at
   startup (catching files added while it was off), and keeps ingesting even
   if one file fails. On the VM, run it under systemd (see migration guide)
   or in a tmux session.

3. Search — either a one-off query on the command line, or queries kept in
   `queries.txt` (one per line, `#` for comments):

   ```
   python search_pdfs.py "your query" [top_k]        # single query
   python search_pdfs.py                             # run all queries in queries.txt
   python search_pdfs.py --file my_queries.txt [top_k]  # run another query file
   ```

   Results print as a Q&A block: your query as **Q**, the retrieved passages
   as **A**, each with source, page, section, score, and a text preview.

4. **Or use the browser UI** — serve the folder over HTTP and open it:

   ```
   python -m http.server 8000
   ```

   then browse to `http://localhost:8000/ui.html`. (Opening `ui.html`
   directly as a file doesn't work in most browsers — the page's origin is
   `null` and Ollama/Qdrant reject it.) The Ollama/Qdrant URLs, model, and
   API key are editable at the top and remembered between visits.

## Configuration — model providers

Embeddings and chat (RAG answers) are configured **independently**, each as
either:

- **`local`** — Ollama (the runtime the code uses by default): a model
  pulled with `ollama pull <model>`
- **`api`** — any OpenAI-compatible REST API (OpenAI, OpenRouter, Together,
  vLLM, LM Studio, ...): `/v1/embeddings` and `/v1/chat/completions` with a
  bearer key

Everything is set through environment variables / `.env` (see
`.env.example`) — switching models or providers needs **no code changes**.

| Env var | Default | Purpose |
|---|---|---|
| `EMBEDDING_PROVIDER` | `local` | `local` (Ollama) or `api` (OpenAI-compatible) |
| `EMBEDDING_BASE_URL` | `http://localhost:11434` | Model server / API root |
| `EMBEDDING_API_KEY` | *(none)* | Bearer key for `api` providers |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Embedding model id |
| `CHAT_PROVIDER` | `local` | `local` or `api` |
| `CHAT_BASE_URL` | `http://localhost:11434` | Model server / API root |
| `CHAT_API_KEY` | *(none)* | Bearer key for `api` providers |
| `CHAT_MODEL` | `qwen3:0.6b` | Chat model for RAG answers |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server address |
| `QDRANT_API_KEY` | *(none)* | Only if your Qdrant has auth enabled |
| `QDRANT_COLLECTION` | `pdfs_<model-slug>` | One collection per embedding model |

Legacy names still work if the new ones are unset: `OLLAMA_URL`,
`EMBED_MODEL`, `RAG_MODEL`.

**Changing the embedding model requires re-indexing.** The vector dimension
is auto-detected from the model's output, and each embedding model gets its
own Qdrant collection (default `pdfs_<model-slug>`, e.g.
`pdfs_qwen3_embedding_0_6b`). If an existing collection's vector size
doesn't match the model, ingestion fails with a clear "re-index" error:
delete the collection and run `ingest_pdfs.py` again.

### Example: API mode

```dotenv
EMBEDDING_PROVIDER=api
EMBEDDING_BASE_URL=https://api.openai.com
EMBEDDING_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
CHAT_PROVIDER=api
CHAT_BASE_URL=https://api.openai.com
CHAT_API_KEY=sk-...
CHAT_MODEL=gpt-4o-mini
```

## Docker

One deployable application image — Qdrant runs **externally** (configured
with `QDRANT_URL` / `QDRANT_API_KEY`); no model weights or secrets are baked
in. Slim base, non-root user, `.dockerignore` excludes `.env`, `pdfs/`, and
caches.

```bash
docker build -t pdf-rag .

# Run as a service: watches a mounted pdfs/ folder and auto-ingests
docker run -d --name pdf-rag \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  -e EMBEDDING_BASE_URL=http://host.docker.internal:11434 \
  -e CHAT_BASE_URL=http://host.docker.internal:11434 \
  -v ./pdfs:/app/pdfs \
  pdf-rag
```

One-off commands (same image):

```bash
docker run --rm -e QDRANT_URL=... -v ./pdfs:/app/pdfs pdf-rag python ingest_pdfs.py
docker run --rm -e QDRANT_URL=... -v ./pdfs:/app/pdfs pdf-rag python search_pdfs.py "your query"
```

API mode: pass `-e EMBEDDING_PROVIDER=api -e EMBEDDING_API_KEY=... -e
CHAT_PROVIDER=api -e CHAT_API_KEY=...`, or `--env-file .env`.

## Incremental ingestion

`ingestion_manifest.json` (per-machine, gitignored) records each ingested
file's SHA-256. On later runs:

- **Unchanged file** → skipped; existing chunks are never overwritten.
- **New file** → its chunks are added; existing chunks untouched.
- **Changed file** → only that file's old points are deleted (filtered by
  `source_name`) and replaced with fresh ones.

## Chunk schema (Qdrant payload)

Mandatory core fields (all chunks):

| Field | Example |
|---|---|
| `chunk_id` | `"7b142e2d-c101-4a17-bada-d086688a53da"` (UUID) |
| `source_id` | SHA-256 of the source file |
| `source_name` | `"NEP_Final_English_0.pdf"` |
| `source_type` | `regulatory` \| `research_paper` \| `transcript` \| `spreadsheet` \| `webinar` |
| `ingestion_date` | `"2026-12-27"` |
| `chunk_index` | `3` |
| `text` | actual chunk content |

Document (PDF) extensions:

| Field | Example |
|---|---|
| `page_number` | `12` |
| `section_title` | `"Skill Requirements"` (heuristic from first short line) |
| `document_version` | `"v1.0"` |

Defaults for `--source-type` and `--document-version` live in `config.py`.
Audio/video and spreadsheet extensions can be added the same way when those
source types are introduced.

## Repository layout

```
.
├── config.py            # env-var driven settings (providers, Qdrant, chunking)
├── providers.py         # local (Ollama) + api (OpenAI-compatible) providers
├── ingest_pdfs.py       # extract → chunk → embed → upsert (incremental)
├── watch_pdfs.py        # auto-triggers ingestion when PDFs are added
├── search_pdfs.py       # CLI search with RAG answers + Q&A output
├── ui.html              # browser search UI (serve over HTTP)
├── queries.txt          # saved queries, one per line
├── requirements.txt     # runtime dependencies
├── requirements-dev.txt # + pytest
├── Dockerfile           # single deployable app image (Qdrant external)
├── .dockerignore
├── docker-compose.yml   # Qdrant service (pinned image, volume)
├── .env.example         # template for all providers/Qdrant settings
├── tests/
│   └── test_providers.py
├── docs/
│   └── MIGRATION_TO_VM.md
└── pdfs/                # your documents
```

## Notes

- Chunking: 900 characters per chunk with 150-character overlap
  (tune `CHUNK_SIZE` / `CHUNK_OVERLAP` in `config.py`).
- If Ollama or Qdrant isn't running, the scripts fail with a message telling
  you which service to start.
- Moving to a VM? See [docs/MIGRATION_TO_VM.md](docs/MIGRATION_TO_VM.md).