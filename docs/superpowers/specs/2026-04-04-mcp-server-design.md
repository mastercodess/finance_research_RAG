# MCP Server for Trading Research RAG — Design Spec

## Overview

Upgrade the existing RAG system (ChromaDB + sentence-transformers, 147 docs / 7,976 chunks) into an MCP server that Claude Code can use natively. Claude Code spawns the server as a subprocess and calls its tools to search, browse, and deep-dive into the trading research corpus.

## Existing System (Reused)

- `rag/config.py` — paths, model names, chunk params
- `rag/extract.py` — HTML + PDF text extraction
- `rag/chunker.py` — paragraph-aware chunking with overlap
- `rag/ingest.py` — scan, extract, chunk, embed into ChromaDB
- `rag/chroma_db/` — persistent vector store (already populated)
- `rag/query.py` — standalone CLI (kept for debugging, not part of MCP flow)

## New/Modified Files

| File | Action | Purpose |
|------|--------|---------|
| `rag/mcp_server.py` | Create | FastMCP server with 4 tools |
| `rag/__main__.py` | Modify | Add `serve` command |
| `rag/requirements.txt` | Modify | Add `mcp` dependency |
| `~/.claude/settings.json` | Modify | Register `trading-research` MCP server |

## Architecture

```
Claude Code
  | (stdio transport)
  v
rag/mcp_server.py (FastMCP, name="trading-research")
  | (loads ChromaDB collection once at startup)
  v
rag/chroma_db/ (persistent, populated by `python -m rag ingest`)
```

### Server Lifecycle

1. Claude Code spawns `python -m rag serve` as a subprocess
2. Server loads the ChromaDB collection once at init (reuses `SentenceTransformerEmbeddingFunction`)
3. All tool calls reuse that collection handle — no per-request disk I/O
4. Server exits when Claude Code closes the stdio connection

### Startup Error Handling

If the ChromaDB collection doesn't exist (no prior ingest), the server prints a clear error:
`"Error: Collection not found. Run 'python -m rag ingest' first."`
and exits with code 1.

## MCP Tools

### `search_papers(query: str, category: str | None = None, n_results: int = 5) -> str`

Semantic search across all indexed chunks.

- Embeds the query and retrieves top-N similar chunks from ChromaDB
- Optional `category` filter (e.g. `"risk_management"`) using ChromaDB `where` clause
- Returns formatted results with title, category, distance score, and snippet
- Snippets are up to 500 characters, truncated at a sentence boundary

**Return format:**
```
[1] "Paper Title" (risk_management) — distance: 0.42
    Snippet text up to 500 chars at a sentence boundary...

[2] "Paper Title" (trading_microstructure) — distance: 0.58
    Snippet text up to 500 chars at a sentence boundary...
```

**Zero results:** Returns `No results found for "query".` (with category noted if filtered). Never returns an empty string.

### `list_categories() -> str`

Returns all category names with document counts.

- Queries distinct `category` values from ChromaDB metadata
- Counts unique `source_file` values per category

**Return format:**
```
computational_finance: 12 papers
general_economics: 27 papers
mathematical_finance: 6 papers
portfolio_management: 5 papers
pricing_of_securities: 3 papers
risk_management: 7 papers
statistical_finance: 6 papers
trading_microstructure: 4 papers
```

### `list_papers(category: str | None = None) -> str`

Lists all paper titles, optionally filtered by category.

- Queries distinct `source_file` + `title` + `category` from ChromaDB metadata
- Shows chunk count per paper (helps gauge paper size)

**Return format:**
```
computational_finance (12 papers):
  - A Controlled Comparison of Deep Learning Architectures... (81 chunks)
  - AI Agents in Financial Markets... (56 chunks)
  ...
```

### `get_paper_summary(title: str, max_chunks: int = 20) -> str`

Returns chunk content for a specific paper, matched by fuzzy title search.

- Searches ChromaDB metadata for papers whose title contains the query string (case-insensitive substring match)
- If multiple papers match, returns a disambiguation message listing the matching titles instead of guessing
- If exactly one paper matches, returns chunks concatenated with numbered separators
- Capped at `max_chunks` with a truncation note when exceeded

**Return format:**
```
Paper: "AI Agents in Financial Markets..." (computational_finance)
Showing 20 of 56 chunks.

[1/20]
First chunk text...

---
[2/20]
Second chunk text...

---
[3/20]
...
```

## CLI Changes

`rag/__main__.py` updated to support three commands:

- `python -m rag ingest` — run ingestion (unchanged)
- `python -m rag query` — standalone CLI loop (unchanged)
- `python -m rag serve` — start MCP server (new)

## settings.json Registration

```json
{
  "mcpServers": {
    "trading-research": {
      "type": "stdio",
      "command": "/Users/Mig/Trading/finance_research/rag/.venv/bin/python",
      "args": ["-m", "rag", "serve"],
      "cwd": "/Users/Mig/Trading/finance_research"
    }
  }
}
```

Uses the venv Python binary directly so dependencies resolve without activation.

## Dependencies

Add to `rag/requirements.txt`:
```
mcp
```

## Typical Usage Flow

1. User: "What papers do you have about portfolio risk?"
2. Claude Code calls `list_categories()` to see the corpus map
3. Claude Code calls `search_papers("portfolio risk")` to find relevant chunks
4. Claude Code calls `get_paper_summary("Implementation Risk in Portfolio Backtesting")` for deeper context
5. Claude Code synthesizes an answer citing specific papers and passages
