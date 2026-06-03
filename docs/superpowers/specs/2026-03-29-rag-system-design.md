# Local RAG System for Trading Research — Design Spec

## Overview

A local RAG (Retrieval-Augmented Generation) system that ingests academic PDFs and HTMLs from the `finance_research/` directory tree, stores embeddings in ChromaDB, and provides a CLI for asking questions answered by Claude with source citations.

## Project Structure

```
rag/
├── __init__.py
├── __main__.py        # entry point: python -m rag [ingest|query]
├── config.py          # paths, model names, chunk params
├── ingest.py          # document extraction + chunking + embedding
├── query.py           # retrieval + Claude answer generation + CLI loop
├── extract.py         # PDF and HTML text extraction
├── chunker.py         # text → overlapping chunks
├── requirements.txt
└── chroma_db/         # persistent vector store (gitignored)
```

## Tech Stack

- **Vector store:** ChromaDB (persistent, local)
- **Embeddings:** sentence-transformers `all-MiniLM-L6-v2` (384-dim) via ChromaDB's built-in `SentenceTransformerEmbeddingFunction`
- **LLM:** `claude-sonnet-4-6` via Anthropic Python SDK
- **PDF extraction:** PyMuPDF (`fitz`)
- **HTML extraction:** BeautifulSoup4
- **Python environment:** venv

## Data Sources

- 55 HTML files + 8 PDFs across 8 category directories:
  - `computational_finance/`, `general_economics/`, `mathematical_finance/`, `portfolio_management/`, `pricing_of_securities/`, `risk_management/`, `statistical_finance/`, `trading_microstructure/`
- Source directory: `finance_research/` (project root), scanned recursively
- File types: `.pdf`, `.html`

## Ingestion Pipeline

```
Scan finance_research/*/*.{pdf,html}
  → extract.py: PDF→text (PyMuPDF), HTML→text (BeautifulSoup)
  → chunker.py: split into ~500-token chunks with 50-token overlap
  → ChromaDB.add(): embed with all-MiniLM-L6-v2, store with metadata
```

### Text Extraction

**HTML:**
- Strip `<script>`, `<style>`, `<nav>`, `<header>`, `<footer>` tags before extracting text
- Use BeautifulSoup `get_text()` on remaining body content

**PDF:**
- PyMuPDF (`fitz`) page-by-page text extraction
- Concatenate pages with double-newline separators

### Chunking Strategy

- Split on double-newlines (paragraph boundaries) first
- If a paragraph exceeds ~500 tokens, split further on sentence boundaries (`. `)
- 50-token overlap between consecutive chunks
- Discard chunks under 30 tokens (headers, footers, noise)

### Metadata per Chunk

```python
{
    "source_file": "relative/path/to/file.html",
    "title": "Paper Title (derived from filename)",
    "category": "risk_management"  # parent directory name
}
```

### Re-ingestion

- Drop and recreate the `trading_research` collection on each ingest run
- No incremental/dedup logic needed

## Query Pipeline

```
User types question
  → Embed question with same model
  → ChromaDB.query(): retrieve top-5 most similar chunks
  → Build prompt with context + question
  → Send to claude-sonnet-4-6 via Anthropic SDK
  → Display answer with source citations
```

### Prompt Structure

```
System: You are a trading research assistant. Answer based on the provided
context. Cite sources using [1], [2], etc. If the context doesn't contain
enough information, say so.

User:
=== Context ===
[1] "Paper Title" (category)
<chunk text>

[2] "Paper Title" (category)
<chunk text>
...
=== Question ===
<user's question>
```

### Citation Display

```
Answer: ... explanation [1][3] ...

Sources:
[1] Paper Title (category)
    "...the relevant passage that was retrieved..."
[2] Paper Title (category)
    "...the relevant passage..."
```

## CLI Interface

**Usage:**
- `python -m rag ingest` — run ingestion (once, or when new papers arrive)
- `python -m rag query` — interactive Q&A loop

**Query loop:**
- Prompt: `Question: `
- Type a question, get an answer with citations
- Type `quit` or `exit` to leave
- Ctrl+C also exits gracefully

## Error Handling

- Skip files that fail extraction (log warning, continue)
- Require `ANTHROPIC_API_KEY` env var — clear error message if missing
- If ChromaDB is empty, prompt user to run ingest first

## Dependencies

```
chromadb
sentence-transformers
anthropic
beautifulsoup4
pymupdf
```
