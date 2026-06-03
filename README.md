# Finance Research RAG

A local retrieval-augmented generation (RAG) system over a corpus of finance and
quantitative-trading research papers. It extracts text from PDFs and HTML, chunks
and embeds it into a persistent vector store, and answers questions with Claude
using only the retrieved passages — every answer carries inline citations, and the
model is instructed to say so when the corpus doesn't cover the question.

The same retrieval layer is exposed as a [Model Context Protocol](https://modelcontextprotocol.io)
(MCP) server, so the corpus is searchable from inside Claude as a set of tools.

## Why

Research libraries grow faster than anyone can read them. I wanted to ask natural
questions across a few hundred papers ("what methods are used to model tail-risk
spillovers?") and get grounded, cited answers instead of guesses — and I wanted it
available directly in my day-to-day assistant, not as a separate app. This is that:
a small, legible pipeline with no managed services, runnable on a laptop.

## Architecture

```
INGEST  (python -m rag ingest)
  category_folders/*.pdf,*.html
        │  extract.py     PyMuPDF (PDF) · BeautifulSoup (HTML)
        ▼
  plain text
        │  chunker.py     ~500-token chunks, 50-token overlap,
        │                 paragraph-aware with sentence-level fallback
        ▼
  chunks + metadata {source_file, title, category}
        │  sentence-transformers  (all-MiniLM-L6-v2, local)
        ▼
  ChromaDB  (persistent, collection "trading_research")

QUERY  (python -m rag query)
  question ─embed─▶ top-k semantic search (+ optional category filter)
           ─▶ numbered context passages
           ─▶ Claude (Sonnet) with a citation-forcing, "admit-when-unsure" system prompt
           ─▶ answer with [1][2] citations + source list

SERVE  (python -m rag serve)
  FastMCP stdio server "trading-research", exposing 4 tools:
    search_papers · list_categories · list_papers · get_paper_summary
```

## Features

- **Multi-format ingestion** — PDF (PyMuPDF) and HTML (BeautifulSoup, with boilerplate tags stripped).
- **Token-aware chunking** — splits on paragraph boundaries, falls back to sentence boundaries for long paragraphs, merges small pieces, and adds overlap so context isn't cut mid-thought.
- **Local embeddings** — `all-MiniLM-L6-v2` via `sentence-transformers`; no embedding API calls, no per-token cost.
- **Persistent vector store** — ChromaDB on disk, with `source_file`, `title`, and `category` metadata for filtering and citation.
- **Grounded generation** — Claude answers only from retrieved context, cites passages as `[1]`, `[2]`, and is instructed to say when the context is insufficient rather than fill the gap.
- **Category filtering** — query a single topic (e.g. `risk_management`) or the whole corpus.
- **MCP server** — the retrieval layer as four tools usable directly inside Claude.

## Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/mastercodess/finance_research_RAG.git
cd finance_research_RAG

# 1. Environment (the MCP config expects the venv at rag/.venv)
python -m venv rag/.venv
source rag/.venv/bin/activate          # Windows: rag\.venv\Scripts\activate
pip install -r rag/requirements.txt

# 2. Get some documents. The corpus isn't shipped (see "Corpus" below);
#    this pulls a few open-access arXiv papers so you can try it immediately.
python fetch_sample_corpus.py

# 3. Build the index: extract -> chunk -> embed -> store
python -m rag ingest

# 4a. Ask questions from the terminal
export ANTHROPIC_API_KEY=sk-...        # needed for query/serve, not for ingest
python -m rag query

# 4b. ...or run it as an MCP server for Claude
python -m rag serve
```

## Corpus

The research papers themselves are **not** included — most are copyrighted by their
publishers, so redistributing them would be improper. `*.pdf` and `*.html` are
git-ignored to keep them out of the repo permanently.

To build your own corpus, drop documents into **top-level category folders**; the
folder name becomes the paper's category:

```
finance_research_RAG/
├── risk_management/        a_paper.pdf
├── portfolio_management/   another.pdf
├── computational_finance/  notes.html
└── ...
```

Then run `python -m rag ingest`. `ingest` rebuilds the index from scratch each run
(it drops and recreates the collection), so re-run it whenever the corpus changes.

## Using it from Claude (MCP)

`.mcp.json` registers the server for Claude Code, pointing at the venv created above
(paths are relative to the repo root):

```json
{
  "mcpServers": {
    "trading-research": {
      "type": "stdio",
      "command": "rag/.venv/bin/python",
      "args": ["-m", "rag", "serve"]
    }
  }
}
```

Once registered, Claude can call:

| Tool | Purpose |
|------|---------|
| `search_papers(query, category?, n_results?)` | Semantic search across the corpus, optionally scoped to one category. |
| `list_categories()` | Categories with per-category paper counts. |
| `list_papers(category?)` | Paper titles, optionally filtered, with chunk counts. |
| `get_paper_summary(title, max_chunks?)` | Full text of one paper by title, with disambiguation when several match. |

## Project layout

```
finance_research_RAG/
├── rag/
│   ├── __main__.py          # CLI entry point: ingest | query | serve
│   ├── config.py            # paths, chunk sizes, embedding model, Claude model, top-k
│   ├── extract.py           # PDF + HTML text extraction
│   ├── chunker.py           # token-aware chunking with overlap
│   ├── ingest.py            # scan -> extract -> chunk -> embed -> ChromaDB
│   ├── query.py             # interactive RAG Q&A (terminal)
│   ├── mcp_server.py        # FastMCP server: the four research tools
│   └── requirements.txt
├── docs/                    # design specs and implementation plans
├── fetch_sample_corpus.py   # pull an open-access arXiv sample
├── .mcp.json                # Claude Code MCP registration
├── LICENSE
└── README.md
```

## Configuration

All knobs live in `rag/config.py`:

| Setting | Default | Notes |
|---------|---------|-------|
| `MAX_CHUNK_TOKENS` | 500 | Target chunk size (approx). |
| `CHUNK_OVERLAP_TOKENS` | 50 | Overlap carried between chunks. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any `sentence-transformers` model. |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Generation model for `query`. |
| `TOP_K` | 5 | Passages retrieved per question. |

## Limitations & notes

Honest about what this is and isn't:

- **Full re-index per run.** `ingest` drops and recreates the collection; there's no incremental update or change detection yet.
- **Approximate token counts.** Chunk sizing estimates tokens as characters / 4 rather than running a real tokenizer — fast, and good enough for retrieval, but not exact.
- **Citations are model-generated** from numbered context, not span-verified against the source.
- **Single collection, category-only filtering.** No hybrid (keyword + vector) search or reranking.
- **No automated eval harness yet** — retrieval quality is currently judged by hand. This is the next thing I'd add.

## License

MIT — see [LICENSE](LICENSE).
