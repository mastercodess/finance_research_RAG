import sys
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from rag.config import (
    PROJECT_ROOT,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    SUPPORTED_EXTENSIONS,
    SKIP_DIRS,
)
from rag.extract import extract_text
from rag.chunker import chunk_text


def _clean_title(filename: str) -> str:
    """Derive a human-readable title from a filename."""
    # Remove extension
    name = Path(filename).stem
    # Replace common separators
    name = name.replace("_", " ").replace("-", " ")
    # Collapse multiple spaces
    return " ".join(name.split())


def _scan_documents(root: Path) -> list[Path]:
    """Find all PDFs and HTMLs under root, skipping certain directories."""
    docs = []
    for path in sorted(root.rglob("*")):
        if any(skip in path.parts for skip in SKIP_DIRS):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(path)
    return docs


def run_ingest():
    """Scan documents, extract text, chunk, embed, and store in ChromaDB."""
    print(f"Scanning {PROJECT_ROOT} for documents...")
    docs = _scan_documents(PROJECT_ROOT)
    print(f"Found {len(docs)} documents")

    if not docs:
        print("No documents found. Nothing to ingest.")
        sys.exit(1)

    # Initialize ChromaDB with persistent storage
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

    # Drop and recreate collection
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection doesn't exist yet
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    total_chunks = 0
    skipped = 0

    for doc_path in docs:
        rel_path = doc_path.relative_to(PROJECT_ROOT)
        category = rel_path.parts[0] if len(rel_path.parts) > 1 else "uncategorized"
        title = _clean_title(doc_path.name)

        try:
            text = extract_text(doc_path)
        except Exception as e:
            print(f"  WARN: skipping {rel_path} — {e}")
            skipped += 1
            continue

        chunks = chunk_text(text)
        if not chunks:
            print(f"  WARN: no chunks from {rel_path}")
            skipped += 1
            continue

        ids = [f"{rel_path}::chunk{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source_file": str(rel_path),
                "title": title,
                "category": category,
            }
            for _ in chunks
        ]

        collection.add(documents=chunks, ids=ids, metadatas=metadatas)
        total_chunks += len(chunks)
        print(f"  {rel_path}: {len(chunks)} chunks")

    print(f"\nDone. {total_chunks} chunks from {len(docs) - skipped} documents.")
    if skipped:
        print(f"Skipped {skipped} documents due to errors.")
