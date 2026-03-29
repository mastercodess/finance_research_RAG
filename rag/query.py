import os
import sys

import anthropic
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from rag.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CLAUDE_MODEL,
    TOP_K,
    SYSTEM_PROMPT,
)


def _get_collection():
    """Load the persistent ChromaDB collection."""
    if not CHROMA_DIR.exists():
        print("Error: No ChromaDB found. Run 'python -m rag ingest' first.")
        sys.exit(1)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
    except Exception:
        print("Error: Collection not found. Run 'python -m rag ingest' first.")
        sys.exit(1)

    if collection.count() == 0:
        print("Error: Collection is empty. Run 'python -m rag ingest' first.")
        sys.exit(1)

    return collection


def _build_context(results: dict) -> tuple[str, list[dict]]:
    """Build the context string and source list from ChromaDB results.

    Returns:
        (context_str, sources) where sources is a list of dicts with
        title, category, and passage for citation display.
    """
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    sources = []
    context_parts = []

    for i, (doc, meta) in enumerate(zip(documents, metadatas), 1):
        title = meta.get("title", "Unknown")
        category = meta.get("category", "unknown")
        context_parts.append(f'[{i}] "{title}" ({category})\n{doc}')
        sources.append({
            "index": i,
            "title": title,
            "category": category,
            "passage": doc[:300] + "..." if len(doc) > 300 else doc,
        })

    context_str = "\n\n".join(context_parts)
    return context_str, sources


def _ask_claude(client: anthropic.Anthropic, question: str, context: str) -> str:
    """Send the question + context to Claude and return the response."""
    user_message = f"=== Context ===\n{context}\n\n=== Question ===\n{question}"

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


def _print_answer(answer: str, sources: list[dict]):
    """Print the answer followed by source citations."""
    print(f"\n{answer}\n")
    print("Sources:")
    for src in sources:
        print(f"  [{src['index']}] {src['title']} ({src['category']})")
        # Indent the passage
        passage_lines = src["passage"].split("\n")
        for line in passage_lines[:3]:
            print(f"      {line.strip()}")
    print()


def run_query():
    """Interactive query loop."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        sys.exit(1)

    collection = _get_collection()
    client = anthropic.Anthropic(api_key=api_key)

    print(f"RAG Query — {collection.count()} chunks indexed")
    print("Type your question (or 'quit' to exit)\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            print("Bye.")
            break

        # Retrieve relevant chunks
        n_results = min(TOP_K, collection.count())
        results = collection.query(query_texts=[question], n_results=n_results)
        context_str, sources = _build_context(results)

        # Ask Claude
        print("\nThinking...")
        try:
            answer = _ask_claude(client, question, context_str)
        except anthropic.APIError as e:
            print(f"\nError querying Claude: {e}\n")
            continue
        _print_answer(answer, sources)
