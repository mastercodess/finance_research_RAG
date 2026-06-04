# RAG System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local RAG system that ingests trading research papers and answers questions via Claude with source citations.

**Architecture:** Two-command CLI (`ingest` / `query`) backed by ChromaDB for vector storage. Ingestion scans the `finance_research/` directory tree for PDFs/HTMLs, extracts text, chunks it, and embeds with sentence-transformers. Query retrieves top-5 chunks, sends them to Claude Sonnet, and displays the answer with cited passages.

**Tech Stack:** Python 3, ChromaDB, sentence-transformers (all-MiniLM-L6-v2), Anthropic SDK (claude-sonnet-4-6), PyMuPDF, BeautifulSoup4

---

## File Map

| File | Responsibility |
|------|---------------|
| `rag/__init__.py` | Package marker (empty) |
| `rag/config.py` | All constants: paths, model names, chunk params |
| `rag/extract.py` | `extract_html(path) → str`, `extract_pdf(path) → str` |
| `rag/chunker.py` | `chunk_text(text, max_tokens, overlap) → list[str]` |
| `rag/ingest.py` | `run_ingest()`: scan → extract → chunk → embed → store |
| `rag/query.py` | `run_query()`: interactive CLI loop with retrieval + Claude |
| `rag/__main__.py` | `python -m rag [ingest\|query]` dispatch |
| `rag/requirements.txt` | Dependencies |

---

### Task 1: Project scaffolding + config

**Files:**
- Create: `rag/__init__.py`
- Create: `rag/config.py`
- Create: `rag/requirements.txt`

- [ ] **Step 1: Create `rag/requirements.txt`**

```
chromadb
sentence-transformers
anthropic
beautifulsoup4
pymupdf
```

- [ ] **Step 2: Create `rag/__init__.py`**

Empty file.

- [ ] **Step 3: Create `rag/config.py`**

```python
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"

# Document scanning
SUPPORTED_EXTENSIONS = {".pdf", ".html"}
SKIP_DIRS = {"rag", "docs", ".git", "__pycache__"}

# Chunking
MAX_CHUNK_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50
MIN_CHUNK_TOKENS = 30
APPROX_CHARS_PER_TOKEN = 4  # rough estimate for English text

# ChromaDB
COLLECTION_NAME = "trading_research"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Claude
CLAUDE_MODEL = "claude-sonnet-4-6"
TOP_K = 5
SYSTEM_PROMPT = (
    "You are a trading research assistant. Answer based on the provided context. "
    "Cite sources using [1], [2], etc. referring to the numbered context passages. "
    "If the context doesn't contain enough information to answer, say so."
)
```

- [ ] **Step 4: Create venv and install dependencies**

Run:
```bash
cd /Users/Mig/Trading/finance_research
python3 -m venv rag/.venv
source rag/.venv/bin/activate
pip install -r rag/requirements.txt
```

Expected: all packages install successfully.

- [ ] **Step 5: Commit**

```bash
git add rag/__init__.py rag/config.py rag/requirements.txt
git commit -m "feat(rag): scaffold project with config and dependencies"
```

---

### Task 2: Text extraction

**Files:**
- Create: `rag/extract.py`

- [ ] **Step 1: Create `rag/extract.py`**

```python
from pathlib import Path

from bs4 import BeautifulSoup
import fitz  # PyMuPDF


STRIP_TAGS = {"script", "style", "nav", "header", "footer"}


def extract_html(path: Path) -> str:
    """Extract plain text from an HTML file, stripping boilerplate tags."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # Collapse excessive blank lines
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_pdf(path: Path) -> str:
    """Extract plain text from a PDF file using PyMuPDF."""
    doc = fitz.open(str(path))
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    return "\n\n".join(pages)


def extract_text(path: Path) -> str:
    """Dispatch to the right extractor based on file extension."""
    ext = path.suffix.lower()
    if ext == ".html":
        return extract_html(path)
    elif ext == ".pdf":
        return extract_pdf(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
```

- [ ] **Step 2: Smoke-test extraction**

Run:
```bash
cd /Users/Mig/Trading/finance_research
source rag/.venv/bin/activate
python -c "
from pathlib import Path
from rag.extract import extract_text
# Test an HTML
html_files = list(Path('risk_management').glob('*.html'))
if html_files:
    text = extract_text(html_files[0])
    print(f'HTML: {html_files[0].name[:60]}...')
    print(f'Extracted {len(text)} chars, first 200: {text[:200]}')
# Test a PDF
pdf_files = list(Path('.').rglob('*.pdf'))
if pdf_files:
    text = extract_text(pdf_files[0])
    print(f'PDF: {pdf_files[0].name[:60]}...')
    print(f'Extracted {len(text)} chars, first 200: {text[:200]}')
"
```

Expected: prints extracted text snippets for both file types.

- [ ] **Step 3: Commit**

```bash
git add rag/extract.py
git commit -m "feat(rag): add HTML and PDF text extraction"
```

---

### Task 3: Text chunking

**Files:**
- Create: `rag/chunker.py`

- [ ] **Step 1: Create `rag/chunker.py`**

```python
from rag.config import MAX_CHUNK_TOKENS, CHUNK_OVERLAP_TOKENS, MIN_CHUNK_TOKENS, APPROX_CHARS_PER_TOKEN


def _token_len(text: str) -> int:
    """Approximate token count from character length."""
    return len(text) // APPROX_CHARS_PER_TOKEN


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split a long paragraph on sentence boundaries."""
    sentences = paragraph.replace(". ", ".\n").split("\n")
    chunks = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current.strip())
            current = sentence
        else:
            current = current + " " + sentence if current else sentence
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks of ~MAX_CHUNK_TOKENS tokens.

    Strategy:
    1. Split on double-newlines (paragraph boundaries)
    2. If a paragraph exceeds max size, split on sentence boundaries
    3. Merge small consecutive paragraphs into chunks up to the limit
    4. Add overlap between chunks
    5. Discard chunks below MIN_CHUNK_TOKENS
    """
    max_chars = MAX_CHUNK_TOKENS * APPROX_CHARS_PER_TOKEN
    overlap_chars = CHUNK_OVERLAP_TOKENS * APPROX_CHARS_PER_TOKEN
    min_chars = MIN_CHUNK_TOKENS * APPROX_CHARS_PER_TOKEN

    # Step 1-2: Split into paragraph-sized pieces
    paragraphs = text.split("\n\n")
    pieces = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) > max_chars:
            pieces.extend(_split_long_paragraph(para, max_chars))
        else:
            pieces.append(para)

    # Step 3: Merge small pieces into chunks up to max_chars
    merged = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > max_chars:
            merged.append(current.strip())
            current = piece
        else:
            current = current + "\n\n" + piece if current else piece
    if current.strip():
        merged.append(current.strip())

    # Step 4: Add overlap
    if len(merged) <= 1:
        chunks = merged
    else:
        chunks = [merged[0]]
        for i in range(1, len(merged)):
            prev = merged[i - 1]
            overlap = prev[-overlap_chars:] if len(prev) > overlap_chars else prev
            # Find a clean break point in the overlap (newline or space)
            clean_start = overlap.find(" ")
            if clean_start > 0:
                overlap = overlap[clean_start + 1:]
            chunks.append(overlap + "\n\n" + merged[i])

    # Step 5: Filter tiny chunks
    return [c for c in chunks if len(c) >= min_chars]
```

- [ ] **Step 2: Smoke-test chunking**

Run:
```bash
cd /Users/Mig/Trading/finance_research
source rag/.venv/bin/activate
python -c "
from pathlib import Path
from rag.extract import extract_text
from rag.chunker import chunk_text
html_files = list(Path('risk_management').glob('*.html'))
text = extract_text(html_files[0])
chunks = chunk_text(text)
print(f'Document: {len(text)} chars -> {len(chunks)} chunks')
for i, c in enumerate(chunks[:3]):
    print(f'  Chunk {i}: {len(c)} chars ({len(c)//4} ~tokens)')
    print(f'    {c[:100]}...')
"
```

Expected: prints chunk count and first 3 chunk previews.

- [ ] **Step 3: Commit**

```bash
git add rag/chunker.py
git commit -m "feat(rag): add paragraph-aware text chunking with overlap"
```

---

### Task 4: Ingestion pipeline

**Files:**
- Create: `rag/ingest.py`

- [ ] **Step 1: Create `rag/ingest.py`**

```python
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
    except ValueError:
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
```

- [ ] **Step 2: Run ingestion**

Run:
```bash
cd /Users/Mig/Trading/finance_research
source rag/.venv/bin/activate
python -m rag.ingest
```

Note: `python -m rag.ingest` won't work yet (no `__main__.py`). Run directly:
```bash
python -c "from rag.ingest import run_ingest; run_ingest()"
```

Expected: prints each document processed with chunk counts, summary at end.

- [ ] **Step 3: Commit**

```bash
git add rag/ingest.py
git commit -m "feat(rag): add ingestion pipeline — scan, extract, chunk, embed"
```

---

### Task 5: Query pipeline + CLI loop

**Files:**
- Create: `rag/query.py`

- [ ] **Step 1: Create `rag/query.py`**

```python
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
    except ValueError:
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
        results = collection.query(query_texts=[question], n_results=TOP_K)
        context_str, sources = _build_context(results)

        # Ask Claude
        print("\nThinking...")
        answer = _ask_claude(client, question, context_str)
        _print_answer(answer, sources)
```

- [ ] **Step 2: Commit**

```bash
git add rag/query.py
git commit -m "feat(rag): add query pipeline with Claude + citation display"
```

---

### Task 6: CLI entry point

**Files:**
- Create: `rag/__main__.py`

- [ ] **Step 1: Create `rag/__main__.py`**

```python
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("ingest", "query"):
        print("Usage: python -m rag [ingest|query]")
        print()
        print("Commands:")
        print("  ingest  Scan documents, extract text, chunk, and embed")
        print("  query   Interactive Q&A with your research papers")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest":
        from rag.ingest import run_ingest
        run_ingest()
    elif command == "query":
        from rag.query import run_query
        run_query()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify both commands**

Run:
```bash
cd /Users/Mig/Trading/finance_research
source rag/.venv/bin/activate
python -m rag
python -m rag ingest
python -m rag query
```

Expected:
- `python -m rag` prints usage
- `python -m rag ingest` runs full ingestion
- `python -m rag query` starts interactive loop (requires ANTHROPIC_API_KEY)

- [ ] **Step 3: Commit**

```bash
git add rag/__main__.py
git commit -m "feat(rag): add CLI entry point with ingest/query dispatch"
```

---

### Task 7: End-to-end verification

- [ ] **Step 1: Run full ingest**

```bash
cd /Users/Mig/Trading/finance_research
source rag/.venv/bin/activate
python -m rag ingest
```

Expected: all 63 documents processed, chunk counts printed.

- [ ] **Step 2: Run a test query**

```bash
ANTHROPIC_API_KEY=<your-key> python -m rag query
```

Type: `What methods exist for portfolio backtesting?`

Expected: Claude answers citing relevant papers with passage excerpts.

- [ ] **Step 3: Final commit**

```bash
git add -A rag/
git commit -m "feat(rag): complete local RAG system for trading research"
```
