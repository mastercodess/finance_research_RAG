import re

from rag.config import MAX_CHUNK_TOKENS, CHUNK_OVERLAP_TOKENS, MIN_CHUNK_TOKENS, APPROX_CHARS_PER_TOKEN


def _token_len(text: str) -> int:
    """Approximate token count from character length."""
    return len(text) // APPROX_CHARS_PER_TOKEN


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split a long paragraph on sentence boundaries."""
    sentences = re.split(r'(?<=[a-z0-9])\. (?=[A-Z])', paragraph)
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
