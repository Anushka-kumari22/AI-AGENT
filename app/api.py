from fastapi.responses import StreamingResponse
from app.memory.chat_store import chat_store

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.core.config import settings
from app.core.logger import logger
from app.core.exceptions import (
    ResearchAssistantError, EmptyInputError,
    OllamaNotRunningError, OllamaTimeoutError,
    FileReadError, EmptyFileError,
    WebSearchError, EmptySearchQueryError,
    LLMResponseError,
)
from app.agent.research_agent import research_agent
from app.tools.file_reader import read_upload_bytes
from app.services.llm_service import llm_service

app = FastAPI(title="AI Research Assistant", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str

class SummarizeRequest(BaseModel):
    text: str

class SearchRequest(BaseModel):
    query: str
    max_results: int = 5
    synthesize: bool = False

class RagAskRequest(BaseModel):
    question: str
    document_text: str = ""

class TranslateRequest(BaseModel):
    text: str
    language: str

# Add new request model with existing models
class ChatRequest(BaseModel):
    question: str
    session_id: str = ""

# Add new routes at bottom
@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        return research_agent.chat(req.question, req.session_id or None)
    except (EmptyInputError, OllamaNotRunningError, OllamaTimeoutError,
            ResearchAssistantError) as e:
        return _err(e, "answer")


@app.post("/chat/new")
async def new_chat_session():
    """Create a new chat session and return its ID."""
    session_id = chat_store.create_session()
    return {"session_id": session_id}


@app.get("/chat/{session_id}/history")
async def get_chat_history(session_id: str):
    """Get full conversation history for a session."""
    session = chat_store.get_session(session_id)
    if not session:
        return {"error": "Session not found.", "session_id": session_id}
    return session.to_dict()


@app.delete("/chat/{session_id}")
async def delete_chat_session(session_id: str):
    """Delete a chat session."""
    deleted = chat_store.delete_session(session_id)
    return {"deleted": deleted, "session_id": session_id}

def _err(e: Exception, key: str = "error") -> dict:
    logger.warning(f"API error: {type(e).__name__}: {e}")
    return {key: str(e)}


@app.get("/")
def root():
    return {"name": "AI Research Assistant", "version": "2.0.0", "model": settings.ollama_model}


@app.get("/health")
def health():
    available = llm_service.is_available()
    return {"ollama": "running" if available else "not running", "model": settings.ollama_model}


@app.post("/ask")
async def ask(req: QuestionRequest):
    try:
        return research_agent.answer(req.question)
    except (EmptyInputError, OllamaNotRunningError, OllamaTimeoutError, ResearchAssistantError) as e:
        return _err(e, "answer")


@app.post("/summarize")
async def summarize(req: SummarizeRequest):
    try:
        return research_agent.summarize(req.text)
    except (EmptyInputError, OllamaNotRunningError, OllamaTimeoutError, ResearchAssistantError) as e:
        return _err(e, "summary")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """
    Upload a .txt or .pdf file.
    Extracts text automatically then applies RAG chunking + summarization.
    """
    try:
        raw      = await file.read()
        filename = file.filename or ""
        ext      = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        # Route to correct reader based on file type
        if ext == "pdf":
            from app.tools.pdf_reader import extract_text_from_pdf_bytes, get_pdf_metadata
            text     = extract_text_from_pdf_bytes(raw, filename)
            metadata = get_pdf_metadata(raw)
            result   = research_agent.summarize_document(text, filename)
            result["pages"]   = metadata["pages"]
            result["title"]   = metadata["title"]
            result["author"]  = metadata["author"]
            return result

        elif ext == "txt":
            text   = read_upload_bytes(raw, filename)
            return research_agent.summarize_document(text, filename)

        else:
            return {"summary": f"Unsupported file type '.{ext}'. Please upload a .txt or .pdf file."}

    except (FileReadError, EmptyFileError) as e:
        return _err(e, "summary")
    except (OllamaNotRunningError, OllamaTimeoutError, ResearchAssistantError) as e:
        return _err(e, "summary")
@app.post("/search")
async def search(req: SearchRequest):
    try:
        return research_agent.search(req.query, req.synthesize)
    except (EmptyInputError, EmptySearchQueryError, WebSearchError, ResearchAssistantError) as e:
        return _err(e, "result")


@app.post("/rag-ask")
async def rag_ask(req: RagAskRequest):
    try:
        return research_agent.rag_answer(req.question, req.document_text)
    except (EmptyInputError, OllamaNotRunningError, OllamaTimeoutError, ResearchAssistantError) as e:
        return _err(e, "answer")


@app.post("/translate")
async def translate(req: TranslateRequest):
    try:
        return research_agent.translate(req.text, req.language)
    except (EmptyInputError, OllamaNotRunningError, OllamaTimeoutError, ResearchAssistantError) as e:
        return _err(e, "translation")
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    Streaming chat endpoint using Server-Sent Events (SSE).
    Returns tokens one by one as they are generated.
    """
    import asyncio

    def generate():
        try:
            for token in research_agent.stream_answer(
                req.question,
                req.session_id or None
            ):
                yield f"data: {token}\n\n"
        except (EmptyInputError, OllamaNotRunningError,
                OllamaTimeoutError, ResearchAssistantError) as e:
            yield f"data: __ERROR__{str(e)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.post("/ask/stream")
async def ask_stream(req: QuestionRequest):
    """
    Streaming one-shot Q&A endpoint.
    No session/memory — just streams the answer.
    """
    from app.agent.prompts import build_qa_prompt

    def generate():
        try:
            prompt = build_qa_prompt(req.question.strip())
            for token in llm_service.stream(prompt):
                yield f"data: {token}\n\n"
            yield "data: __DONE__\n\n"
        except (OllamaNotRunningError, OllamaTimeoutError,
                LLMResponseError, ResearchAssistantError) as e:
            yield f"data: __ERROR__{str(e)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )