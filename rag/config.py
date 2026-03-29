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
