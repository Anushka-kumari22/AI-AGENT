from app.services.llm_service import llm_service
from app.agent.prompts import (
    build_summarize_prompt,
    build_chunk_prompt,
    build_merge_prompt,
    build_qa_prompt,
)
from app.core.logger import logger


def summarize(text: str) -> str:
    logger.debug(f"summarizer.summarize | words={len(text.split())}")
    return llm_service.generate(build_summarize_prompt(text))


def summarize_chunk(chunk: str, index: int) -> str:
    return llm_service.generate(build_chunk_prompt(chunk, index))


def summarize_chunks(chunks: list[str]) -> str:
    logger.info(f"summarizer.summarize_chunks | {len(chunks)} chunks")
    summaries = [summarize_chunk(c, i + 1) for i, c in enumerate(chunks)]
    return llm_service.generate(build_merge_prompt(summaries))


def answer_question(question: str) -> str:
    return llm_service.generate(build_qa_prompt(question))