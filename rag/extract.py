import re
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
    # Collapse runs of 3+ newlines to double-newlines (preserve paragraph boundaries)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Strip trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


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
