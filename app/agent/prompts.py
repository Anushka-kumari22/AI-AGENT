# ── Q&A ──────────────────────────────────────────────────────────────────────

QUESTION_ANSWER_PROMPT = """\
You are a knowledgeable and helpful research assistant.
Answer the following question clearly, accurately, and concisely.
If you are uncertain, say so honestly rather than guessing.

Question: {question}

Answer:\
"""

RAG_QUESTION_ANSWER_PROMPT = """\
You are a knowledgeable research assistant.
Use ONLY the context provided below to answer the question.
If the context does not contain enough information, say so clearly.

Context:
{context}

Question: {question}

Answer:\
"""

# ── Summarization ─────────────────────────────────────────────────────────────

DIRECT_SUMMARIZE_PROMPT = """\
You are a helpful research assistant.
Summarize the following text clearly, concisely, and accurately.
Preserve the key points and main ideas.

Text:
{text}

Summary:\
"""

CHUNK_SUMMARIZE_PROMPT = """\
Summarize section {index} of a document briefly and clearly.
Keep the most important information.

Section {index}:
{chunk}

Section Summary:\
"""

MERGE_SUMMARIES_PROMPT = """\
You are a research assistant.
Below are summaries of individual sections of a longer document.
Combine them into one single, coherent, well-structured final summary.
Do not repeat yourself. Keep it concise.

Section Summaries:
{combined}

Final Summary:\
"""

# ── Search ────────────────────────────────────────────────────────────────────

SEARCH_SYNTHESIS_PROMPT = """\
You are a research assistant.
Below are web search results for the query: "{query}"

Search Results:
{results}

Based on these results, provide a clear and concise answer or summary.

Answer:\
"""

# ── Translate ─────────────────────────────────────────────────────────────────

TRANSLATE_PROMPT = """\
You are a professional translator. Your ONLY job is to translate text.

STRICT RULES:
- Output ONLY the translated text in {language}
- Do NOT output the original text
- Do NOT explain anything
- Do NOT add notes or comments
- If you cannot translate, output: "Translation not available"

Translate this text to {language}:

{text}

{language} translation:\
"""


# ── Builders ──────────────────────────────────────────────────────────────────

def build_qa_prompt(question: str) -> str:
    return QUESTION_ANSWER_PROMPT.format(question=question)

def build_rag_qa_prompt(question: str, context: str) -> str:
    return RAG_QUESTION_ANSWER_PROMPT.format(question=question, context=context)

def build_summarize_prompt(text: str) -> str:
    return DIRECT_SUMMARIZE_PROMPT.format(text=text)

def build_chunk_prompt(chunk: str, index: int) -> str:
    return CHUNK_SUMMARIZE_PROMPT.format(chunk=chunk, index=index)

def build_merge_prompt(chunk_summaries: list[str]) -> str:
    combined = "\n\n".join(f"Section {i+1}: {s}" for i, s in enumerate(chunk_summaries))
    return MERGE_SUMMARIES_PROMPT.format(combined=combined)

def build_search_synthesis_prompt(query: str, results: str) -> str:
    return SEARCH_SYNTHESIS_PROMPT.format(query=query, results=results)

def build_translate_prompt(text: str, language: str) -> str:
    return TRANSLATE_PROMPT.format(text=text, language=language)
# ── Chat with History ─────────────────────────────────────────────────────────

CHAT_WITH_HISTORY_PROMPT = """\
You are a helpful research assistant with memory of the conversation.
Use the conversation history below to give contextually aware answers.
If the user refers to something mentioned earlier, use that context.

Conversation History:
{history}

Current Question: {question}

Answer:\
"""

def build_chat_prompt(question: str, history: list[dict]) -> str:
    """Build a prompt that includes conversation history."""
    if not history:
        return build_qa_prompt(question)

    history_text = ""
    for turn in history:
        role    = "User" if turn["role"] == "user" else "Assistant"
        history_text += f"{role}: {turn['content']}\n"

    return CHAT_WITH_HISTORY_PROMPT.format(
        history=history_text.strip(),
        question=question,
    )
# ── Streaming ─────────────────────────────────────────────────────────────────

STREAM_SYSTEM_PROMPT = """\
You are a helpful research assistant. Answer clearly and concisely.\
"""