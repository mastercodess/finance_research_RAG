# MCP Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wrap the existing trading research RAG system as an MCP server with 4 tools that Claude Code can call natively.

**Architecture:** A single `mcp_server.py` using FastMCP exposes `search_papers`, `list_categories`, `list_papers`, and `get_paper_summary` over stdio. The server loads the existing ChromaDB collection once at startup. Claude Code spawns it as a subprocess via `settings.json`.

**Tech Stack:** Python 3, FastMCP (`mcp` package), ChromaDB, sentence-transformers

---

## File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `rag/requirements.txt` | Modify | Add `mcp` dependency |
| `rag/mcp_server.py` | Create | FastMCP server: init ChromaDB, define 4 tools |
| `rag/__main__.py` | Modify | Add `serve` command to CLI router |
| `~/.claude/settings.json` | Modify | Register `trading-research` MCP server |

---

### Task 1: Add `mcp` dependency

**Files:**
- Modify: `rag/requirements.txt`

- [ ] **Step 1: Add `mcp` to requirements.txt**

Edit `rag/requirements.txt` to append `mcp` at the end:

```
chromadb
sentence-transformers
anthropic
beautifulsoup4
pymupdf
mcp
```

- [ ] **Step 2: Install the dependency**

Run:
```bash
cd /Users/Mig/Trading/finance_research
source rag/.venv/bin/activate
pip install mcp
```

Expected: `mcp` and its dependencies install successfully.

- [ ] **Step 3: Verify import**

Run:
```bash
source rag/.venv/bin/activate
python -c "from mcp.server.fastmcp import FastMCP; print('FastMCP OK')"
```

Expected: prints `FastMCP OK`.

- [ ] **Step 4: Commit**

```bash
git add rag/requirements.txt
git commit -m "feat(rag): add mcp dependency for MCP server"
```

---

### Task 2: Create MCP server with collection init and `search_papers` tool

**Files:**
- Create: `rag/mcp_server.py`

- [ ] **Step 1: Create `rag/mcp_server.py` with server init and `search_papers`**

```python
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
```

- [ ] **Step 2: Verify syntax**

Run:
```bash
source rag/.venv/bin/activate
python -c "import rag.mcp_server; print('Import OK')"
```

Expected: prints `Import OK` (this also validates the collection loads).

- [ ] **Step 3: Commit**

```bash
git add rag/mcp_server.py
git commit -m "feat(rag): add MCP server with search_papers tool"
```

---

### Task 3: Add `list_categories` and `list_papers` tools

**Files:**
- Modify: `rag/mcp_server.py`

- [ ] **Step 1: Add `list_categories` tool**

Append after the `search_papers` function in `rag/mcp_server.py`:

```python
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
```

- [ ] **Step 2: Add `list_papers` tool**

Append after `list_categories`:

```python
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
```

- [ ] **Step 3: Verify both tools import**

Run:
```bash
source rag/.venv/bin/activate
python -c "
from rag.mcp_server import list_categories, list_papers
print(list_categories())
print('---')
print(list_papers('risk_management'))
"
```

Expected: prints category counts, then risk_management papers with chunk counts.

- [ ] **Step 4: Commit**

```bash
git add rag/mcp_server.py
git commit -m "feat(rag): add list_categories and list_papers MCP tools"
```

---

### Task 4: Add `get_paper_summary` tool

**Files:**
- Modify: `rag/mcp_server.py`

- [ ] **Step 1: Add `get_paper_summary` tool**

Append after `list_papers` in `rag/mcp_server.py`:

```python
@mcp.tool()
def get_paper_summary(title: str, max_chunks: int = 20) -> str:
    """Get the full content of a specific paper by title.

    Uses case-insensitive substring matching. If multiple papers match,
    returns a disambiguation list instead.

    Args:
        title: The paper title (or substring) to search for.
        max_chunks: Maximum number of chunks to return (default 20).
    """
    all_metadata = _collection.get(include=["metadatas"])["metadatas"]

    # Find matching papers (case-insensitive substring)
    title_lower = title.lower()
    matching_papers = {}
    for meta in all_metadata:
        if title_lower in meta["title"].lower():
            key = meta["source_file"]
            if key not in matching_papers:
                matching_papers[key] = {
                    "title": meta["title"],
                    "category": meta["category"],
                }

    if not matching_papers:
        return f'No paper found matching "{title}".'

    if len(matching_papers) > 1:
        lines = [f'Multiple papers match "{title}". Please be more specific:\n']
        for info in matching_papers.values():
            lines.append(f'  - "{info["title"]}" ({info["category"]})')
        return "\n".join(lines)

    # Exactly one match — retrieve its chunks
    source_file = list(matching_papers.keys())[0]
    info = matching_papers[source_file]

    result = _collection.get(
        where={"source_file": source_file},
        include=["documents", "metadatas"],
    )

    documents = result["documents"]
    total = len(documents)
    show = min(total, max_chunks)

    header = f'Paper: "{info["title"]}" ({info["category"]})'
    if total > max_chunks:
        header += f"\nShowing {show} of {total} chunks."

    parts = [header, ""]
    for i, doc in enumerate(documents[:show]):
        parts.append(f"[{i + 1}/{show}]")
        parts.append(doc)
        if i < show - 1:
            parts.append("\n---")

    return "\n".join(parts)
```

- [ ] **Step 2: Test disambiguation**

Run:
```bash
source rag/.venv/bin/activate
python -c "
from rag.mcp_server import get_paper_summary
# Should trigger disambiguation (common word)
print(get_paper_summary('Risk'))
"
```

Expected: prints "Multiple papers match" with a list of matching titles.

- [ ] **Step 3: Test single match**

Run:
```bash
source rag/.venv/bin/activate
python -c "
from rag.mcp_server import get_paper_summary
print(get_paper_summary('Implementation Risk in Portfolio Backtesting')[:500])
"
```

Expected: prints the paper header with numbered chunks.

- [ ] **Step 4: Commit**

```bash
git add rag/mcp_server.py
git commit -m "feat(rag): add get_paper_summary MCP tool with disambiguation"
```

---

### Task 5: Add `serve` command and run function

**Files:**
- Modify: `rag/mcp_server.py`
- Modify: `rag/__main__.py`

- [ ] **Step 1: Add `run_server` to `mcp_server.py`**

Append at the bottom of `rag/mcp_server.py`:

```python
def run_server():
    """Start the MCP server over stdio."""
    mcp.run()
```

- [ ] **Step 2: Update `rag/__main__.py`**

Replace the entire content of `rag/__main__.py` with:

```python
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("ingest", "query", "serve"):
        print("Usage: python -m rag [ingest|query|serve]")
        print()
        print("Commands:")
        print("  ingest  Scan documents, extract text, chunk, and embed")
        print("  query   Interactive Q&A with your research papers")
        print("  serve   Start MCP server for Claude Code integration")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest":
        from rag.ingest import run_ingest
        run_ingest()
    elif command == "query":
        from rag.query import run_query
        run_query()
    elif command == "serve":
        from rag.mcp_server import run_server
        run_server()


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify `python -m rag` shows updated usage**

Run:
```bash
source rag/.venv/bin/activate
python -m rag
```

Expected: prints usage with `ingest`, `query`, and `serve` commands.

- [ ] **Step 4: Commit**

```bash
git add rag/mcp_server.py rag/__main__.py
git commit -m "feat(rag): add serve command to CLI for MCP server"
```

---

### Task 6: Register MCP server in Claude Code settings

**Files:**
- Modify: `~/.claude/settings.json`

- [ ] **Step 1: Read current settings.json**

Read `~/.claude/settings.json` to see if `mcpServers` key already exists.

- [ ] **Step 2: Add `trading-research` MCP server**

Add or merge into `~/.claude/settings.json`:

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

If the file already has an `mcpServers` key with other servers, add the `trading-research` entry alongside them without removing existing entries.

- [ ] **Step 3: Commit all rag changes**

```bash
git add rag/
git commit -m "feat(rag): complete MCP server with 4 research tools"
```

---

### Task 7: End-to-end verification

- [ ] **Step 1: Test the MCP server starts**

Run:
```bash
source rag/.venv/bin/activate
cd /Users/Mig/Trading/finance_research
timeout 10 python -m rag serve 2>&1 || true
```

Expected: server starts without errors (it will hang waiting for stdio input — the timeout kills it, which is fine).

- [ ] **Step 2: Restart Claude Code**

The user must restart Claude Code for the new MCP server to load. After restart, verify with:

```
/mcp
```

Expected: `trading-research` appears in the list of connected MCP servers with 4 tools.

- [ ] **Step 3: Test the tools in Claude Code**

Ask Claude Code: "What categories of trading research papers do you have access to?"

Expected: Claude Code calls `list_categories()` and returns the 8 categories with paper counts.

Ask Claude Code: "Search for papers about portfolio backtesting risk"

Expected: Claude Code calls `search_papers("portfolio backtesting risk")` and returns relevant chunks with citations.
