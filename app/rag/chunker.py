from app.core.config import settings
from app.core.logger import logger


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping word-level chunks."""
    chunk_size = chunk_size if chunk_size is not None else settings.rag_chunk_size
    overlap    = overlap    if overlap    is not None else settings.rag_overlap

    if not text or not text.strip():
        return []

    words  = text.split()
    total  = len(words)
    chunks = []
    i      = 0

    while i < total:
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        if i + chunk_size >= total:
            break
        i += chunk_size - overlap

    logger.debug(f"Chunker | words={total} | chunks={len(chunks)}")
    return chunks


def is_long_text(text: str, threshold: int | None = None) -> bool:
    """Return True if text word count exceeds the RAG threshold."""
    threshold = threshold if threshold is not None else settings.rag_long_threshold
    return len(text.split()) > threshold


def get_word_count(text: str) -> int:
    """Return the word count of a string."""
    return len(text.split()) if text else 0