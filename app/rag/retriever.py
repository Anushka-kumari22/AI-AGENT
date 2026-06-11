from app.core.config import settings
from app.core.logger import logger


def retrieve_relevant_chunks(
    query: str,
    chunks: list[str],
    top_k: int | None = None,
) -> list[str]:
    top_k = top_k if top_k is not None else settings.rag_top_k

    if not chunks:
        return []
    if not query or not query.strip():
        return chunks[:top_k]

    query_words = set(query.lower().split())
    scored = [(len(query_words & set(c.lower().split())), c) for c in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)

    logger.debug(f"Retriever | chunks={len(chunks)} | top_k={top_k}")
    return [c for _, c in scored[:top_k]]


def build_context(chunks: list[str], separator: str = "\n\n---\n\n") -> str:
    return separator.join(chunks)