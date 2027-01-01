"""Semantic search + RAG answers over the ingested PDFs.

Usage:
    python search_pdfs.py "your query" [top_k]   # single query
    python search_pdfs.py                        # run all queries in queries.txt
    python search_pdfs.py --file my_queries.txt  # run queries from another file

Pipeline: embed the query with the configured embedding provider, retrieve
the top chunks from Qdrant, then ask the configured chat provider for a
direct answer grounded in those chunks. Sources are always shown alongside
the answer. Query files: one query per line; blank lines and lines starting
with # are ignored.

Providers and models come from environment variables / .env — see config.py.
"""

import sys
from pathlib import Path

import requests
from qdrant_client import QdrantClient

from config import get_settings
from providers import (ConfigError, build_chat_provider,
                       build_embedding_provider)

QUERIES_FILE = "queries.txt"
RAG_TOP_K = 5  # chunks passed to the chat model for answer generation

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the question using only the provided "
    "document chunks. If the chunks do not contain the answer, say: "
    "'The documents do not contain enough information to answer this.' "
    "Do not guess or use outside knowledge. "
    "Cite sources briefly, e.g. (NEP_Final_English_0.pdf, page 7)."
)


def build_rag_user_prompt(query: str, hits: list,
                          graph_context: dict | None = None) -> str:
    """Chunk context (+ optional graph neighbours) + question for the chat
    provider."""
    context = "\n\n".join(
        f"[Chunk {i + 1}] ({h.payload.get('source_name', '?')}, "
        f"page {h.payload.get('page_number', '?')}): {h.payload.get('text', '')}"
        for i, h in enumerate(hits)
    )
    if graph_context:
        related = "\n".join(
            f"  - {line}" for lines in graph_context.values() for line in lines
        )
        if related:
            context += (f"\n\nRelated chunks from the knowledge graph:\n"
                        f"{related}")
    return (f"Document chunks:\n\n{context}\n\nQuestion: {query}\n\n"
            f"Answer concisely using only the chunks above.")


def generate_answer(chat_provider, query: str, hits: list,
                    graph_context: dict | None = None) -> str | None:
    """RAG: synthesize a direct answer from the retrieved chunks.

    Returns None (chunks-only output) if the chat provider fails — the
    system prompt makes the model say so when the chunks lack the answer.
    """
    if not hits:
        return None
    try:
        return chat_provider.chat(
            SYSTEM_PROMPT, build_rag_user_prompt(query, hits, graph_context))
    except requests.RequestException as e:
        print(f"  (RAG answer skipped: {e} — is '{chat_provider.model}' "
              f"available? Check CHAT_* settings in .env)")
        return None


def load_queries(path: Path) -> list[str]:
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            queries.append(line)
    return queries


def retrieve(client: QdrantClient, embed_provider, query: str,
             collection: str, top_k: int, retriever=None) -> list:
    """Retrieve top chunks.

    With a QdrantNeo4jRetriever (graph layer enabled) each hit is joined
    with its Neo4j node; on any graph failure we fall back to plain Qdrant
    vector search so answers never depend on Neo4j being up.
    """
    try:
        vector = embed_provider.embed([query])[0]
    except requests.RequestException as e:
        sys.exit(f"Embedding failed ({embed_provider.model}): {e}\n"
                 f"Check EMBEDDING_* settings in .env")

    if retriever is not None:
        try:
            from graphrag import GraphHit
            result = retriever.search(query_vector=vector, top_k=top_k)
            items = getattr(result, "items", result)  # RetrieverResult or list
            return [GraphHit(item) for item in items]
        except Exception as e:
            print(f"  (graph retrieval failed: {e} — falling back to vector search)")

    return client.query_points(
        collection_name=collection,
        query=vector,
        limit=top_k,
    ).points


def search(client: QdrantClient, embed_provider, chat_provider,
           query: str, collection: str, top_k: int = RAG_TOP_K,
           retriever=None, driver=None) -> None:
    """Run one query and print the result as a Q&A block."""
    print("\n" + "=" * 70)
    print(f"Q: {query}")
    print("-" * 70)

    hits = retrieve(client, embed_provider, query, collection, top_k,
                    retriever=retriever)

    if not hits:
        print("A: No results (is the collection populated? run ingest_pdfs.py first).")
        return

    # Optional graph context: neighbour chunks of the same documents.
    graph_context = None
    if driver is not None:
        from graphrag import expand_neighbours
        ids = [h.payload.get("neo4j_id") or str(getattr(h, "id", ""))
               for h in hits]
        ids = [i for i in ids if i]
        if ids:
            graph_context = expand_neighbours(driver, ids) or None

    # RAG: direct answer synthesized from the retrieved chunks.
    answer = generate_answer(chat_provider, query, hits, graph_context)
    if answer:
        print(f"\nA: {answer}")
        print("\nSupporting chunks:")
    else:
        print("A:")
    for rank, hit in enumerate(hits, start=1):
        p = hit.payload or {}
        score = hit.score
        source = p.get("source_name", p.get("source", "?"))
        page = p.get("page_number", p.get("page", "?"))
        section = p.get("section_title")
        section_str = f" | {section}" if section else ""
        print(f"\n  [{rank}] {source} | page {page}{section_str} | score {score:.4f}")
        text = p.get("text", "")
        preview = text[:400] + ("..." if len(text) > 400 else "")
        for line in preview.splitlines() or [preview]:
            print(f"      {line}")


def main() -> None:
    args = sys.argv[1:]
    settings = get_settings()

    try:
        embed_provider = build_embedding_provider(settings)
        chat_provider = build_chat_provider(settings)
    except ConfigError as e:
        sys.exit(str(e))

    try:
        client = QdrantClient(url=settings.qdrant_url,
                              api_key=settings.qdrant_api_key,
                              timeout=30)
    except Exception as e:  # unexpected client construction failure
        sys.exit(f"Could not connect to Qdrant ({settings.qdrant_url}): {e}")

    print(f"Embedding: {settings.embedding_provider}/{embed_provider.model} | "
          f"Chat: {settings.chat_provider}/{chat_provider.model} | "
          f"Collection: {settings.collection}")

    # Optional Neo4j graph layer (GRAPH_ENABLED=true): QdrantNeo4jRetriever
    # joins vector hits with graph nodes. Failures fall back to vector search.
    retriever = driver = None
    if settings.graph_enabled:
        try:
            import graphrag
            driver = graphrag.open_driver(settings)
            retriever = graphrag.build_retriever(settings, driver=driver,
                                                 client=client)
            print(f"GraphRAG: enabled ({settings.neo4j_url})")
        except Exception as e:
            print(f"WARNING: Neo4j graph layer unavailable ({e}) — "
                  f"using plain vector search. Check NEO4J_* settings in .env.")
            retriever = driver = None

    if args and args[0] == "--file":
        if len(args) < 2:
            sys.exit("Usage: python search_pdfs.py --file <queries_file> [top_k]")
        path = Path(args[1])
        if not path.is_file():
            sys.exit(f"Query file not found: {path}")
        top_k = int(args[2]) if len(args) > 2 else RAG_TOP_K
        queries = load_queries(path)
        if not queries:
            sys.exit(f"No queries found in {path}")
        for q in queries:
            search(client, embed_provider, chat_provider, q,
                   settings.collection, top_k, retriever=retriever,
                   driver=driver)
    elif args:
        query = args[0]
        top_k = int(args[1]) if len(args) > 1 else RAG_TOP_K
        search(client, embed_provider, chat_provider, query,
               settings.collection, top_k, retriever=retriever,
               driver=driver)
    else:
        path = Path(QUERIES_FILE)
        if not path.is_file():
            sys.exit(
                f'No query given and {QUERIES_FILE} not found.\n'
                f'Usage: python search_pdfs.py "your query" [top_k]\n'
                f'   or: put queries in {QUERIES_FILE} (one per line) and run without arguments.'
            )
        queries = load_queries(path)
        if not queries:
            sys.exit(f"No queries found in {path} (add one query per line).")
        print(f"Running {len(queries)} queries from {path}")
        for q in queries:
            search(client, embed_provider, chat_provider, q, settings.collection,
                   retriever=retriever, driver=driver)


if __name__ == "__main__":
    main()