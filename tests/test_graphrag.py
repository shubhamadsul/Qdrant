"""Tests for the pure (no Neo4j server needed) parts of graphrag.py:
record -> graph-node mapping and the retriever-record adapter."""

from graphrag import ID_PROPERTY_EXTERNAL, GraphHit, to_graph_rows


def make_record(source="Doc A.pdf", idx=0, point_id="pid-0"):
    return {
        "payload": {
            "chunk_id": f"uuid-{source}-{idx}",
            "source_id": "hash-" + source,
            "source_name": source,
            "source_type": "regulatory",
            "ingestion_date": "2027-01-01",
            "chunk_index": idx,
            "text": f"Text of chunk {idx} of {source}.",
            "page_number": idx + 1,
            "section_title": "Intro",
            "document_version": "v1.0",
            ID_PROPERTY_EXTERNAL: point_id,
        },
        "point_id": point_id,
    }


def test_to_graph_rows_maps_records_to_nodes():
    records = [make_record(idx=0, point_id="pid-0"),
               make_record(idx=1, point_id="pid-1")]
    chunks, docs = to_graph_rows(records)

    assert len(chunks) == 2 and len(docs) == 1
    doc = docs[0]
    assert doc["id"] == "Doc A.pdf"          # doc nodes keyed by source_name
    assert doc["source_type"] == "regulatory"

    chunk = chunks[0]
    assert chunk["id"] == "pid-0"            # chunk nodes keyed by neo4j_id
    assert chunk["chunk_index"] == 0
    assert chunk["page_number"] == 1
    assert chunk["section_title"] == "Intro"
    assert chunk["text"].startswith("Text of chunk 0")


def test_to_graph_rows_multiple_documents():
    records = [make_record(source="A.pdf", point_id="a-0"),
               make_record(source="B.pdf", point_id="b-0")]
    chunks, docs = to_graph_rows(records)
    assert len(docs) == 2
    assert {d["id"] for d in docs} == {"A.pdf", "B.pdf"}
    assert len(chunks) == 2


def test_graph_hit_adapts_retriever_record():
    record = {
        "score": 0.87,
        "text": "Some chunk text.",
        "metadata": {"source_name": "Meta.pdf"},
        "neo4j_node": {
            "id": "pid-9",
            "source_name": "Node.pdf",
            "page_number": 4,
            "section_title": "Results",
            "chunk_index": 9,
            "text": "Node text.",
        },
    }
    hit = GraphHit(record)
    assert hit.score == 0.87
    assert hit.payload["text"] == "Some chunk text."  # record text wins
    assert hit.payload["source_name"] == "Node.pdf"   # node beats metadata
    assert hit.payload["page_number"] == 4
    assert hit.payload["neo4j_id"] == "pid-9"


def test_graph_hit_minimal_record():
    hit = GraphHit({"score": 0.5, "text": "bare"})
    assert hit.payload["text"] == "bare"
    assert hit.payload["source_name"] == "?"
    assert hit.payload["page_number"] == "?"
    assert hit.payload["section_title"] is None


def test_graph_hit_retriever_result_item():
    """The shape QdrantNeo4jRetriever.search actually returns with our
    result formatter: .content + .metadata (RetrieverResultItem-like)."""

    class Item:  # stand-in for neo4j_graphrag.types.RetrieverResultItem
        def __init__(self, content, metadata):
            self.content = content
            self.metadata = metadata

    item = Item(
        content="Graph joined chunk text.",
        metadata={
            "score": 0.91,
            "neo4j_node": {
                "id": "pid-7", "source_name": "Doc B.pdf",
                "page_number": 12, "section_title": "Findings",
                "chunk_index": 7, "text": "node text",
            },
        },
    )
    hit = GraphHit(item)
    assert hit.score == 0.91
    assert hit.payload["text"] == "Graph joined chunk text."  # content wins
    assert hit.payload["source_name"] == "Doc B.pdf"
    assert hit.payload["page_number"] == 12
    assert hit.payload["neo4j_id"] == "pid-7"