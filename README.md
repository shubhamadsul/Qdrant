# PDF → Qdrant vector store (qwen3-embedding:0.6b)

Semantic search over PDF documents. PDFs are chunked, embedded with
`qwen3-embedding:0.6b` via Ollama, and stored in a Qdrant collection.

## Stack

- **Qdrant** — Docker container `qdrant-pdf` at `http://localhost:6333`,
  data persisted in the `qdrant_pdf_storage` volume. Auto-restarts with
  `--restart unless-stopped`; also defined in `docker-compose.yml`.
- **Ollama** — native Windows app at `http://localhost:11434` (autostarts at
  login), model `qwen3-embedding:0.6b` (1024-dim vectors, cosine distance).

## Moving to a VM

No code changes needed — `config.py` reads environment variables:

| Env var | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `EMBED_MODEL` | `qwen3-embedding:0.6b` | Embedding model tag |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server address |
| `QDRANT_COLLECTION` | `pdfs` | Collection name |

Steps on the VM:

1. Copy this folder (scripts + `pdfs/` + `ingestion_manifest.json`).
2. `docker compose up -d` (starts Qdrant with persistence).
3. Install Ollama and `ollama pull qwen3-embedding:0.6b`.
4. To carry the existing vectors over, either copy the Qdrant volume
   (`docker run --rm -v qdrant_pdf_storage:/qdrant/storage -v ${PWD}:/backup
   alpine cp -a /qdrant/storage /backup/qdrant_backup`) or just re-run
   `python ingest_pdfs.py` on the VM to rebuild from the PDFs.

## Usage

1. Put PDF files into `pdfs/`.
2. Ingest (incremental — only new or changed files are embedded):

   ```
   python ingest_pdfs.py            # uses ./pdfs
   python ingest_pdfs.py some/folder --source-type research_paper --document-version v2.1
   ```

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
   `null` and Ollama/Qdrant reject it.) Type a question, pick how many
   results, hit Search. The Ollama/Qdrant URLs and model are editable at the
   top and remembered between visits (handy after moving to a VM).

## Incremental ingestion

`ingestion_manifest.json` records each ingested file's SHA-256. On later
runs:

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

## Files

| File | Purpose |
|---|---|
| `config.py` | URLs, model name, collection, chunking parameters, schema defaults |
| `ingest_pdfs.py` | extract → chunk → embed → upsert into Qdrant (incremental) |
| `search_pdfs.py` | embed a query and run similarity search |
| `queries.txt` | saved queries, one per line (run with no arguments) |
| `ui.html` | browser search UI — open directly, no server needed |
| `ingestion_manifest.json` | file → SHA-256 map driving incremental ingestion |

## Notes

- Chunking: 900 characters per chunk with 150-character overlap
  (tune `CHUNK_SIZE` / `CHUNK_OVERLAP` in `config.py`).
- If Ollama or Qdrant isn't running, the scripts fail with a message telling
  you which service to start.