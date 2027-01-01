"""Optional Neo4j GraphRAG layer on top of the PDF -> Qdrant pipeline.

When GRAPH_ENABLED=true, ingestion also writes a small knowledge graph to
Neo4j (one SourceDocument node per PDF, one Chunk node per chunk, joined by
FROM_DOCUMENT relationships), and search uses QdrantNeo4jRetriever so every
vector hit is enriched with its graph node — the pattern from the
neo4j-graphrag examples:

    retriever = QdrantNeo4jRetriever(
        driver=neo4j_driver,
        client=QdrantClient(url="http://localhost:6333"),
        collection_name="{collection_name}",
        id_property_external="neo4j_id",
        id_property_neo4j="id",
    )
    retriever.search(query_vector=[...], top_k=5)

Every Qdrant point payload carries `neo4j_id` (equal to the point id), and
each Neo4j node carries the same value in its `id` property, so the
retriever can join the two stores.

Environment (see config.py):
    GRAPH_ENABLED   true|false (default false — everything works without Neo4j)
    NEO4J_URL       (default neo4j://localhost:7687)
    NEO4J_USER      (default neo4j)
    NEO4J_PASSWORD  (default password)

Run standalone to build/sync the graph from an existing Qdrant collection
(useful as a one-off backfill for points ingested before neo4j_id existed):

    python graphrag.py [collection_name]
"""

import sys

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from config import get_settings

# Property names used to join Qdrant payloads with Neo4j nodes.
ID_PROPERTY_EXTERNAL = "neo4j_id"   # key inside the Qdrant point payload
ID_PROPERTY_NEO4J = "id"            # property on the Neo4j node

DOC_UPSERT_CYPHER = """
UNWIND $docs AS d
MERGE (doc:SourceDocument {id: d.id})
SET doc.source_name = d.source_name,
    doc.source_type = d.source_type,
    doc.document_version = d.document_version
"""

CHUNK_UPSERT_CYPHER = """
UNWIND $chunks AS c
MERGE (chunk:Chunk {id: c.id})
SET chunk.chunk_id = c.chunk_id,
    chunk.chunk_index = c.chunk_index,
    chunk.text = c.text,
    chunk.page_number = c.page_number,
    chunk.section_title = c.section_title,
    chunk.source_name = c.source_name,
    chunk.source_type = c.source_type,
    chunk.document_version = c.document_version
WITH chunk, c
MATCH (doc:SourceDocument {id: c.source_name})
MERGE (chunk)-[:FROM_DOCUMENT]->(doc)
"""

# Neighbour chunks of the same document (chunk_index +/- 1) for graph context.
NEIGHBOURS_CYPHER = """
UNWIND $ids AS seed_id
MATCH (c:Chunk)-[:FROM_DOCUMENT]->(d:SourceDocument)
WHERE c.id = seed_id
MATCH (n:Chunk)-[:FROM_DOCUMENT]->(d)
WHERE n.id <> c.id
  AND n.chunk_index IN [c.chunk_index - 1, c.chunk_index + 1]
RETURN c.id AS seed_id,
       n.chunk_index AS neighbour_index,
       n.text AS neighbour_text,
       c.source_name AS source_name
ORDER BY n.chunk_index
"""


def graph_enabled(settings=None) -> bool:
    """True when the Neo4j graph layer is switched on."""
    settings = settings or get_settings()
    return settings.graph_enabled


def open_driver(settings=None):
    """Neo4j driver for the configured instance (caller closes it)."""
    from neo4j import GraphDatabase
    settings = settings or get_settings()
    return GraphDatabase.driver(
        settings.neo4j_url,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )


def _default_formatter(record):
    """Result formatter for QdrantNeo4jRetriever.

    The library default is str(record) (ugly); this puts the chunk text in
    `content` and the matched node's properties + score in `metadata`, which
    is what GraphHit consumes.
    """
    from neo4j_graphrag.types import RetrieverResultItem
    props = dict(record["node"].items())
    return RetrieverResultItem(
        content=props.get("text", ""),
        metadata={"neo4j_node": props, "score": float(record["score"])},
    )


def build_retriever(settings=None, driver=None, client=None):
    """QdrantNeo4jRetriever joining Qdrant points with Neo4j nodes."""
    from neo4j_graphrag.retrievers import QdrantNeo4jRetriever
    settings = settings or get_settings()
    driver = driver or open_driver(settings)
    client = client or QdrantClient(url=settings.qdrant_url,
                                   api_key=settings.qdrant_api_key,
                                   timeout=30)
    return QdrantNeo4jRetriever(
        driver=driver,
        client=client,
        collection_name=settings.collection,
        id_property_external=ID_PROPERTY_EXTERNAL,
        id_property_neo4j=ID_PROPERTY_NEO4J,
        result_formatter=_default_formatter,
    )


# ---------------------------------------------------------------- graph writing

def to_graph_rows(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pure mapping: ingest records -> (chunk_nodes, doc_nodes) dicts.

    Doc nodes are keyed by source_name (stable across re-ingests); chunk
    nodes by the point's neo4j_id (deterministic uuid5, also stable).
    """
    doc_nodes: dict[str, dict] = {}
    chunk_nodes: dict[str, dict] = {}
    for r in records:
        p = r["payload"]
        doc_nodes[p["source_name"]] = {
            "id": p["source_name"],
            "source_name": p["source_name"],
            "source_type": p["source_type"],
            "document_version": p["document_version"],
        }
        chunk_nodes[p[ID_PROPERTY_EXTERNAL]] = {
            "id": p[ID_PROPERTY_EXTERNAL],
            "chunk_id": p["chunk_id"],
            "chunk_index": p["chunk_index"],
            "text": p["text"],
            "page_number": p["page_number"],
            "section_title": p.get("section_title"),
            "source_name": p["source_name"],
            "source_type": p["source_type"],
            "document_version": p["document_version"],
        }
    return list(chunk_nodes.values()), list(doc_nodes.values())


def sync_records(driver, records: list[dict]) -> tuple[int, int]:
    """Upsert graph nodes for a batch of ingest records.

    Replaces all Chunk nodes of each affected document first, so re-ingested
    files never leave stale chunks behind. Returns (docs, chunks) counts.
    """
    chunks, docs = to_graph_rows(records)
    with driver.session() as session:
        for doc in docs:
            session.run(
                "MATCH (c:Chunk {source_name: $name}) DELETE c",
                name=doc["source_name"],
            )
        session.run(DOC_UPSERT_CYPHER, docs=docs)
        session.run(CHUNK_UPSERT_CYPHER, chunks=chunks)
    return len(docs), len(chunks)


def sync_collection(client: QdrantClient, driver, collection: str) -> tuple[int, int]:
    """Build the graph from an existing Qdrant collection (backfill).

    Points ingested before the neo4j_id field existed get it added (and are
    re-upserted with the unchanged vector), then all nodes are synced.
    """
    points, offset = [], None
    while True:
        batch, offset = client.scroll(collection_name=collection, limit=100,
                                     offset=offset, with_payload=True,
                                     with_vectors=True)
        points.extend(batch)
        if offset is None:
            break

    records, backfilled = [], []
    for pt in points:
        pid = str(pt.id)
        payload = dict(pt.payload or {})
        if ID_PROPERTY_EXTERNAL not in payload:
            payload[ID_PROPERTY_EXTERNAL] = pid
            backfilled.append(PointStruct(id=pid, vector=pt.vector,
                                          payload=payload))
        records.append({"payload": payload, "point_id": pid})

    if backfilled:
        client.upsert(collection_name=collection, points=backfilled)
    docs, chunks = sync_records(driver, records)
    return docs, chunks


# ---------------------------------------------------------------- graph reading

class GraphHit:
    """Adapts a retriever record to the .payload/.score interface the rest of
    search_pdfs.py expects from Qdrant hits.

    Accepts a RetrieverResultItem (.content/.metadata — what
    QdrantNeo4jRetriever.search returns with our result formatter) or a
    plain dict (tests / older library versions).
    """

    def __init__(self, record):
        if hasattr(record, "content"):  # RetrieverResultItem
            content = record.content
            meta = record.metadata or {}
            self.score = float(meta.get("score", 0.0) or 0.0)
        else:  # dict
            content = record.get("text", "")
            meta = record
            self.score = float(record.get("score", 0.0) or 0.0)
        node = meta.get("neo4j_node") or {}

        def pick(key, default="?"):
            for source in (node, meta):
                value = source.get(key)
                if value not in (None, ""):
                    return value
            return default

        text = content if isinstance(content, str) and content else node.get("text", "")
        self.payload = {
            "text": text,
            "source_name": pick("source_name"),
            "page_number": pick("page_number"),
            "section_title": pick("section_title", None),
            "chunk_index": pick("chunk_index"),
            "neo4j_id": node.get("id") or meta.get("neo4j_id"),
        }


def expand_neighbours(driver, neo4j_ids: list[str]) -> dict[str, list[str]]:
    """Related chunks (same document, chunk_index +/- 1) per seed chunk.

    Returns {seed_id: ["<source> p<index>: <text preview>", ...]}. Any
    failure yields an empty dict — graph context is a bonus, never required.
    """
    try:
        with driver.session() as session:
            result = session.run(NEIGHBOURS_CYPHER, ids=list(neo4j_ids))
            neighbours: dict[str, list[str]] = {}
            for row in result:
                preview = (row["neighbour_text"] or "")[:200]
                neighbours.setdefault(row["seed_id"], []).append(
                    f"{row['source_name']} chunk {row['neighbour_index']}: {preview}"
                )
            return neighbours
    except Exception:
        return {}


def main() -> None:
    settings = get_settings()
    collection = sys.argv[1] if len(sys.argv) > 1 else settings.collection

    if not settings.graph_enabled:
        print("NOTE: GRAPH_ENABLED is not true — the graph layer is off.")
        print("      Set GRAPH_ENABLED=true in .env to use it; continuing "
              "with the sync anyway for this run.")

    client = QdrantClient(url=settings.qdrant_url,
                          api_key=settings.qdrant_api_key, timeout=30)
    names = [c.name for c in client.get_collections().collections]
    if collection not in names:
        sys.exit(f"Collection '{collection}' not found in {settings.qdrant_url}. "
                 f"Existing: {', '.join(names) or '(none)'}. Run ingest_pdfs.py first.")

    driver = open_driver(settings)
    try:
        docs, chunks = sync_collection(client, driver, collection)
        print(f"Graph synced into '{collection}': {docs} SourceDocument node(s), "
              f"{chunks} Chunk node(s).")
    finally:
        driver.close()


if __name__ == "__main__":
    main()