import sys
from collections import defaultdict

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from mcp.server.fastmcp import FastMCP

from rag.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K,
)

# --- Server init ---

mcp = FastMCP(name="trading-research")

def _load_collection():
    """Load the persistent ChromaDB collection. Exit with clear error if missing."""
    if not CHROMA_DIR.exists():
        print("Error: No ChromaDB found. Run 'python -m rag ingest' first.", file=sys.stderr)
        sys.exit(1)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
    except Exception:
        print("Error: Collection not found. Run 'python -m rag ingest' first.", file=sys.stderr)
        sys.exit(1)

    if collection.count() == 0:
        print("Error: Collection is empty. Run 'python -m rag ingest' first.", file=sys.stderr)
        sys.exit(1)

    return collection


_collection = _load_collection()


# --- Helpers ---

def _truncate_at_sentence(text: str, max_chars: int = 500) -> str:
    """Truncate text at a sentence boundary near max_chars."""
    if len(text) <= max_chars:
        return text
    # Look for the last sentence-ending punctuation before max_chars
    truncated = text[:max_chars]
    for end in (". ", ".\n", "? ", "! "):
        last = truncated.rfind(end)
        if last > max_chars // 2:
            return truncated[: last + 1].strip()
    # No good sentence boundary — hard truncate with ellipsis
    return truncated.strip() + "..."


# --- Tools ---

@mcp.tool()
def search_papers(query: str, category: str | None = None, n_results: int = 5) -> str:
    """Search trading research papers by semantic similarity.

    Args:
        query: The search query (natural language).
        category: Optional category filter (e.g. "risk_management", "trading_microstructure").
        n_results: Number of results to return (default 5).
    """
    n_results = min(n_results, _collection.count())
    where = {"category": category} if category else None

    results = _collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not documents:
        msg = f'No results found for "{query}"'
        if category:
            msg += f" in category {category}"
        return msg + "."

    parts = []
    for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), 1):
        title = meta.get("title", "Unknown")
        cat = meta.get("category", "unknown")
        snippet = _truncate_at_sentence(doc, 500)
        parts.append(f'[{i}] "{title}" ({cat}) — distance: {dist:.2f}\n    {snippet}')

    return "\n\n".join(parts)


@mcp.tool()
def list_categories() -> str:
    """List all paper categories with document counts."""
    all_metadata = _collection.get(include=["metadatas"])["metadatas"]

    # Count unique source_files per category
    category_files = defaultdict(set)
    for meta in all_metadata:
        category_files[meta["category"]].add(meta["source_file"])

    lines = []
    for cat in sorted(category_files):
        count = len(category_files[cat])
        lines.append(f"{cat}: {count} papers")

    return "\n".join(lines)


@mcp.tool()
def list_papers(category: str | None = None) -> str:
    """List all paper titles, optionally filtered by category.

    Args:
        category: Optional category filter (e.g. "risk_management").
    """
    if category:
        result = _collection.get(where={"category": category}, include=["metadatas"])
    else:
        result = _collection.get(include=["metadatas"])

    all_metadata = result["metadatas"]

    # Group by category, count chunks per paper
    cat_papers = defaultdict(lambda: defaultdict(int))
    for meta in all_metadata:
        cat = meta["category"]
        title = meta["title"]
        cat_papers[cat][title] += 1

    lines = []
    for cat in sorted(cat_papers):
        papers = cat_papers[cat]
        lines.append(f"{cat} ({len(papers)} papers):")
        for title in sorted(papers):
            lines.append(f"  - {title} ({papers[title]} chunks)")

    return "\n".join(lines)
