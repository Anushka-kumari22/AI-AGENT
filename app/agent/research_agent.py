from app.core.logger import logger
from app.core.exceptions import EmptyInputError
from app.services.llm_service import llm_service
from app.rag.chunker import chunk_text, is_long_text, get_word_count
from app.rag.retriever import retrieve_relevant_chunks, build_context
from app.agent.prompts import (
    build_qa_prompt,
    build_rag_qa_prompt,
    build_summarize_prompt,
    build_chunk_prompt,
    build_merge_prompt,
    build_search_synthesis_prompt,
    build_translate_prompt,
)
from app.tools.web_search import search_and_format


class ResearchAgent:

    def answer(self, question: str) -> dict:
        question = question.strip()
        if not question:
            raise EmptyInputError("question")
        logger.info(f"Agent.answer | q={question[:80]}")
        return {"answer": llm_service.generate(build_qa_prompt(question))}

    def rag_answer(self, question: str, document_text: str = "") -> dict:
        question = question.strip()
        if not question:
            raise EmptyInputError("question")
        if not document_text.strip():
            logger.info("Agent.rag_answer | no document, fallback to direct Q&A")
            return self.answer(question)
        chunks   = chunk_text(document_text)
        relevant = retrieve_relevant_chunks(question, chunks)
        context  = build_context(relevant)
        answer   = llm_service.generate(build_rag_qa_prompt(question, context))
        return {"answer": answer, "rag": True, "chunks_used": len(relevant), "total_chunks": len(chunks)}

    def summarize(self, text: str) -> dict:
        text = text.strip()
        if not text:
            raise EmptyInputError("text")
        if is_long_text(text):
            logger.info("Agent.summarize | long → RAG pipeline")
            return self._summarize_with_rag(text)
        summary = llm_service.generate(build_summarize_prompt(text))
        return {"summary": summary, "chunks_used": 1, "word_count": get_word_count(text)}

    def summarize_document(self, text: str, filename: str = "") -> dict:
        text = text.strip()
        if not text:
            raise EmptyInputError("file content")
        logger.info(f"Agent.summarize_document | file={filename}")
        result = self._summarize_with_rag(text)
        result["filename"] = filename
        return result

    def _summarize_with_rag(self, text: str) -> dict:
        chunks = chunk_text(text)
        logger.info(f"RAG summarize | {len(chunks)} chunks")
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            summary = llm_service.generate(build_chunk_prompt(chunk, i + 1))
            chunk_summaries.append(summary)
        final_summary = llm_service.generate(build_merge_prompt(chunk_summaries))
        return {"summary": final_summary, "chunks_used": len(chunks), "word_count": get_word_count(text)}

    def search(self, query: str, synthesize: bool = False) -> dict:
        query = query.strip()
        if not query:
            raise EmptyInputError("query")
        logger.info(f"Agent.search | q={query[:80]}")
        formatted = search_and_format(query)
        result = {"result": formatted, "query": query}
        if synthesize and "Error" not in formatted:
            result["synthesis"] = llm_service.generate(
                build_search_synthesis_prompt(query, formatted)
            )
        return result

    def translate(self, text: str, language: str) -> dict:
        text     = text.strip()
        language = language.strip()
        if not text:
            raise EmptyInputError("text")
        if not language:
            raise EmptyInputError("language")
        logger.info(f"Agent.translate | lang={language} | len={len(text)}")
        translation = llm_service.generate(build_translate_prompt(text, language))
        return {"translation": translation, "language": language}
    def chat(self, question: str, session_id: str | None = None) -> dict:
        """
        Stateful chat with memory.
        Stores each turn and injects history into the prompt.
        """
        from app.memory.chat_store import chat_store
        from app.agent.prompts import build_chat_prompt

        question = question.strip()
        if not question:
            raise EmptyInputError("question")

        # Get or create session
        session = chat_store.get_or_create(session_id)
        logger.info(f"Agent.chat | session={session.session_id} | turns={len(session.turns)}")

        # Build prompt with history
        history = session.get_history(max_turns=10)
        prompt  = build_chat_prompt(question, history)

        # Get answer
        answer = llm_service.generate(prompt)

        # Store both turns
        session.add_turn("user",      question)
        session.add_turn("assistant", answer)

        return {
            "answer":     answer,
            "session_id": session.session_id,
            "turn":       len(session.turns) // 2,
        }
    def stream_answer(self, question: str, session_id: str | None = None):
        """
        Streaming version of chat().
        Yields tokens one by one, stores full answer in session after.
        Used by the /chat/stream SSE endpoint.
        """
        from app.memory.chat_store import chat_store
        from app.agent.prompts import build_chat_prompt

        question = question.strip()
        if not question:
            raise EmptyInputError("question")

        session  = chat_store.get_or_create(session_id)
        history  = session.get_history(max_turns=10)
        prompt   = build_chat_prompt(question, history)

        logger.info(f"Agent.stream_answer | session={session.session_id}")

        full_answer = ""
        for token in llm_service.stream(prompt):
            full_answer += token
            yield token

        # Store turns after streaming completes
        session.add_turn("user",      question)
        session.add_turn("assistant", full_answer)

        # Yield final metadata as a special marker
        import json
        yield f"\n\n__META__{json.dumps({'session_id': session.session_id, 'turn': len(session.turns) // 2})}"

research_agent = ResearchAgent()