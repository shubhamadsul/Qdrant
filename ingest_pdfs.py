"""Ingest PDFs into Qdrant using qwen3-embedding:0.6b via Ollama.

Usage:
    python ingest_pdfs.py [pdf_dir] [--source-type TYPE] [--document-version V]

Incremental behavior: each ingested file is recorded in
ingestion_manifest.json with its SHA-256. On later runs, unchanged files are
skipped (existing chunks are never overwritten); new files are added, and
changed files replace only their own chunks (old points deleted by
source_name filter, new ones upserted).

The pipeline is also exposed as ingest() for programmatic use
(e.g. watch_pdfs.py auto-triggers it when new PDFs appear).

Chunk payload schema (all chunks):
    chunk_id, source_id, source_name, source_type, ingestion_date,
    chunk_index, text
Document extensions:
    page_number, section_title, document_version
Graph join key:
    neo4j_id  (matches the Neo4j node 'id' when GRAPH_ENABLED=true)
"""

import argparse
import hashlib
import json
import re
import sys
import uuid
from datetime import date
from pathlib import Path

import requests
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    FilterSelector, Filter, FieldCondition, MatchValue,
)

from config import (
    get_settings, DISTANCE, PDF_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
    DEFAULT_SOURCE_TYPE, DEFAULT_DOCUMENT_VERSION,
)
from providers import ConfigError, build_embedding_provider

NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # DNS namespace
BATCH_SIZE = 16
MANIFEST_PATH = Path("ingestion_manifest.json")

SOURCE_TYPES = {"regulatory", "research_paper", "transcript", "spreadsheet", "webinar"}


# ---------------------------------------------------------------- helpers

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def detect_section_title(raw_text: str) -> str | None:
    """Heuristic: first short line without terminal punctuation."""
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) <= 80 and not line.endswith((".", ",", ":")):
            return line
    return None


# Pages where pypdf extracts less than this many characters are considered
# sparse (scanned/image-heavy) and get an OCR fallback attempt.
OCR_MIN_TEXT_CHARS = 100


def _ocr_page_text(pdf_path: Path, page_number: int) -> str | None:
    """Optional OCR fallback for sparse pages.

    Requires pypdfium2 + pytesseract (and the tesseract binary). Returns
    None — i.e. keeps the pypdf text — when the OCR stack is unavailable
    or fails, so ingestion never breaks over missing OCR tooling.
    """
    try:
        import os
        import shutil

        import pypdfium2 as pdfium
        import pytesseract
    except ImportError:
        return None
    # pytesseract may not find tesseract.exe on PATH (fresh shells, services):
    # fall back to the standard Windows install location.
    if not shutil.which("tesseract"):
        default = (Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
                   / "Tesseract-OCR" / "tesseract.exe")
        if default.exists():
            pytesseract.tesseract_cmd = str(default)
    try:
        doc = pdfium.PdfDocument(str(pdf_path))
        bitmap = doc[page_number - 1].render(scale=2.0)  # ~144 DPI
        return pytesseract.image_to_string(bitmap.to_pil()).strip()
    except Exception:
        return None


def extract_pages(pdf_path: Path) -> list[tuple[int, str, str | None]]:
    """Return [(page_number, cleaned_text, section_title), ...] for pages with text.

    Sparse pages (little or no extractable text) fall back to OCR when the
    OCR stack is available, so scanned PDFs still yield usable chunks.
    """
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").strip()
        if len(raw) < OCR_MIN_TEXT_CHARS:
            ocr_text = _ocr_page_text(pdf_path, i)
            if ocr_text and len(ocr_text) > len(raw):
                raw = ocr_text
        if not raw:
            continue
        title = detect_section_title(raw)
        text = re.sub(r"\s+", " ", raw)
        pages.append((i, text, title))
    return pages


def filter_chunks(chunks: list[str], min_chars: int = 40) -> list[str]:
    """Drop near-empty chunks (page numbers, stray punctuation, ...) so they
    don't pollute retrieval results."""
    return [c for c in chunks if len(c.strip()) >= min_chars]


def chunk_text(text: str) -> list[str]:
    """Split text into ~CHUNK_SIZE-character chunks with overlap."""
    if len(text) <= CHUNK_SIZE:
        return [text]
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for start in range(0, len(text), step):
        chunks.append(text[start:start + CHUNK_SIZE])
        if start + CHUNK_SIZE >= len(text):
            break
    return chunks


def embed_all(provider, records: list[dict]) -> list[list[float]]:
    """Embed every chunk through the configured provider, in batches."""
    vectors = []
    for i in range(0, len(records), BATCH_SIZE):
        batch = [r["payload"]["text"] for r in records[i:i + BATCH_SIZE]]
        vectors.extend(provider.embed(batch))
        print(f"  embedded {min(i + BATCH_SIZE, len(records))}/{len(records)} chunks")
    return vectors


def build_records(pdf_path: Path, file_hash: str, source_type: str,
                  doc_version: str, min_chunk_chars: int = 40) -> list[dict]:
    """Return [{'payload': {...}, 'point_id': str}, ...] for one PDF."""
    pages = extract_pages(pdf_path)
    if not pages:
        print(f"  WARNING: no extractable text in {pdf_path.name}, skipped")
        return []

    today = date.today().isoformat()
    records = []
    chunk_index = 0
    for page_num, text, section in pages:
        for chunk in filter_chunks(chunk_text(text), min_chunk_chars):
            # Deterministic point id; the same value joins Qdrant and Neo4j
            # when the graph layer is enabled (see graphrag.py).
            point_id = str(uuid.uuid5(NAMESPACE, f"{pdf_path.name}:{chunk_index}"))
            payload = {
                "chunk_id": str(uuid.uuid4()),
                "source_id": file_hash,
                "source_name": pdf_path.name,
                "source_type": source_type,
                "ingestion_date": today,
                "chunk_index": chunk_index,
                "text": chunk,
                "page_number": page_num,
                "section_title": section,
                "document_version": doc_version,
                "neo4j_id": point_id,
            }
            records.append({"payload": payload, "point_id": point_id})
            chunk_index += 1

    print(f"  {pdf_path.name}: {len(pages)} pages, {len(records)} chunks")
    return records


def check_dimension(existing_size: int, detected: int, collection: str,
                    model: str) -> None:
    """Fail with a clear re-indexing message when dimensions disagree."""
    if existing_size != detected:
        raise ValueError(
            f"Collection '{collection}' has vectors of size {existing_size}, "
            f"but embedding model '{model}' returns {detected}-dimensional "
            f"vectors.\nChanging the embedding model requires re-indexing: "
            f"delete the collection (DELETE /collections/{collection} or the "
            f"Qdrant UI) and re-run ingest_pdfs.py."
        )


def delete_file_points(client: QdrantClient, collection: str, source_name: str) -> None:
    client.delete(
        collection_name=collection,
        points_selector=FilterSelector(filter=Filter(must=[
            FieldCondition(key="source_name", match=MatchValue(value=source_name)),
        ])),
    )


# ---------------------------------------------------------------- pipeline

def ingest(pdf_dir: Path | str = PDF_DIR,
           source_type: str = DEFAULT_SOURCE_TYPE,
           doc_version: str = DEFAULT_DOCUMENT_VERSION) -> dict:
    """Run the full pipeline over a directory of PDFs.

    Returns a summary dict: {"ingested": int, "skipped": [names],
    "total_points": int}. Raises on service failures so callers (e.g. the
    watcher) can log and keep running.
    """
    pdf_dir = Path(pdf_dir)
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    settings = get_settings()
    try:
        provider = build_embedding_provider(settings)
    except ConfigError as e:
        raise ConfigError(f"Embedding provider misconfigured: {e}") from e
    collection = settings.collection

    # One case-insensitive glob; dedupe by resolved path (Windows-safe).
    pdf_files = sorted({p.resolve() for p in pdf_dir.glob("*.pdf")})
    if not pdf_files:
        return {"ingested": 0, "skipped": [], "total_points": None,
                "note": f"no PDF files found in {pdf_dir.resolve()}"}

    manifest = load_manifest()
    to_ingest, skipped = [], []
    for pdf_path in pdf_files:
        file_hash = file_sha256(pdf_path)
        entry = manifest.get(pdf_path.name)
        # Skip only if the file is unchanged AND was ingested with the same
        # embedding model (a model change means a new collection => re-ingest).
        if (entry and entry.get("sha256") == file_hash
                and entry.get("embedding_model") == provider.model):
            skipped.append(pdf_path.name)
        else:
            to_ingest.append((pdf_path, file_hash, "replaced" if entry else "new"))

    print(f"Found {len(pdf_files)} PDF(s) in {pdf_dir.resolve()}")
    for name in skipped:
        print(f"  SKIP (unchanged, existing chunks kept): {name}")

    if not to_ingest:
        print("Nothing new to ingest.")
        return {"ingested": 0, "skipped": skipped, "total_points": None}

    # Build chunk records for new/changed files.
    all_records, all_hashes = [], {}
    for pdf_path, file_hash, status in to_ingest:
        print(f"  {status.upper()}: {pdf_path.name}")
        records = build_records(pdf_path, file_hash, source_type, doc_version,
                                settings.min_chunk_chars)
        if records:
            all_records.extend(records)
            all_hashes[pdf_path.name] = (file_hash, len(records))

    if not all_records:
        return {"ingested": 0, "skipped": skipped, "total_points": None,
                "note": "no extractable text in any PDF"}

    print(f"Embedding with '{provider.model}' "
          f"(provider: {settings.embedding_provider})...")
    vectors = embed_all(provider, all_records)
    dim = len(vectors[0])  # dimension auto-detected from the model's output
    print(f"Model returns {dim}-dimensional vectors.")

    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key,
                          timeout=30)
    collections = [c.name for c in client.get_collections().collections]
    if collection not in collections:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance[DISTANCE]),
        )
        print(f"Created collection '{collection}' (size={dim}, distance={DISTANCE})")
    else:
        info = client.get_collection(collection)
        check_dimension(info.config.params.vectors.size, dim,
                        collection, provider.model)

    # Replace chunks for changed files, keep everything else untouched.
    for pdf_path, file_hash, status in to_ingest:
        if status == "replaced":
            delete_file_points(client, collection, pdf_path.name)

    points = [
        PointStruct(id=r["point_id"], vector=v, payload=r["payload"])
        for r, v in zip(all_records, vectors)
    ]
    client.upsert(collection_name=collection, points=points)

    # Optional Neo4j graph layer: sync nodes for the just-ingested records.
    # Failures are warnings only — the vector store stays the source of truth.
    if settings.graph_enabled:
        try:
            import graphrag
            driver = graphrag.open_driver(settings)
            try:
                docs, chunks = graphrag.sync_records(driver, all_records)
                print(f"Graph: synced {docs} document + {chunks} chunk node(s) "
                      f"to Neo4j ({settings.neo4j_url}).")
            finally:
                driver.close()
        except Exception as e:
            print(f"WARNING: Neo4j graph sync failed ({e}) — continuing with "
                  f"the vector store only. Check NEO4J_* settings in .env.")

    today = date.today().isoformat()
    for name, (file_hash, n_chunks) in all_hashes.items():
        manifest[name] = {
            "sha256": file_hash,
            "ingestion_date": today,
            "chunks": n_chunks,
            "source_type": source_type,
            "document_version": doc_version,
            "embedding_model": provider.model,
        }
    save_manifest(manifest)

    count = client.count(collection).count
    print(f"Ingested {len(points)} new chunks; collection now holds {count} points.")
    return {"ingested": len(points), "skipped": skipped, "total_points": count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into Qdrant.")
    parser.add_argument("pdf_dir", nargs="?", default=PDF_DIR)
    parser.add_argument("--source-type", default=DEFAULT_SOURCE_TYPE,
                        choices=sorted(SOURCE_TYPES))
    parser.add_argument("--document-version", default=DEFAULT_DOCUMENT_VERSION)
    args = parser.parse_args()

    try:
        ingest(args.pdf_dir, args.source_type, args.document_version)
    except FileNotFoundError as e:
        sys.exit(str(e))
    except ConfigError as e:
        sys.exit(str(e))
    except requests.RequestException as e:
        sys.exit(f"Service call failed: {e}\n"
                 f"Is the model server and Qdrant running, and are the "
                 f"URLs/API keys in .env correct?")
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()