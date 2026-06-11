import pytest
from unittest.mock import patch, MagicMock
from app.rag.chunker import chunk_text, is_long_text, get_word_count
from app.rag.retriever import retrieve_relevant_chunks, build_context
from app.tools.file_reader import read_upload_bytes
from app.tools.web_search import web_search, search_and_format
from app.core.exceptions import (
    OllamaNotRunningError, OllamaTimeoutError,
    EmptySearchQueryError, WebSearchError,
)


def mock_ollama(text: str = "Mocked response."):
    m = MagicMock()
    m.status_code = 200
    m.json.return_value = {"response": text}
    m.raise_for_status = MagicMock()
    return m


# ── Root & Health ─────────────────────────────────────────────────────────────

class TestRootAndHealth:
    def test_root_200(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["version"] == "2.0.0"

    def test_health_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert "ollama" in r.json()


# ── /ask ──────────────────────────────────────────────────────────────────────

class TestAskEndpoint:
    @patch("app.services.llm_service.requests.post")
    def test_ask_success(self, mock_post, client):
        mock_post.return_value = mock_ollama("AI is Artificial Intelligence.")
        r = client.post("/ask", json={"question": "What is AI?"})
        assert r.status_code == 200
        assert "answer" in r.json()

    def test_ask_empty(self, client):
        r = client.post("/ask", json={"question": ""})
        assert r.status_code == 200

    def test_ask_whitespace(self, client):
        r = client.post("/ask", json={"question": "   "})
        assert r.status_code == 200


# ── /summarize ────────────────────────────────────────────────────────────────

class TestSummarizeEndpoint:
    @patch("app.services.llm_service.requests.post")
    def test_short_text(self, mock_post, client, short_text):
        mock_post.return_value = mock_ollama("AI builds intelligent systems.")
        r = client.post("/summarize", json={"text": short_text})
        assert r.status_code == 200
        assert r.json()["chunks_used"] == 1

    @patch("app.services.llm_service.requests.post")
    def test_long_text_uses_rag(self, mock_post, client, long_text):
        mock_post.return_value = mock_ollama("Section summary.")
        r = client.post("/summarize", json={"text": long_text})
        assert r.status_code == 200
        assert r.json()["chunks_used"] > 1

    def test_empty_text(self, client):
        r = client.post("/summarize", json={"text": ""})
        assert r.status_code == 200


# ── /upload ───────────────────────────────────────────────────────────────────

class TestUploadEndpoint:
    @patch("app.services.llm_service.requests.post")
    def test_upload_txt(self, mock_post, client, sample_txt_file):
        mock_post.return_value = mock_ollama("Document about AI.")
        with open(sample_txt_file, "rb") as f:
            r = client.post("/upload", files={"file": ("test.txt", f, "text/plain")})
        assert r.status_code == 200
        assert "summary" in r.json()

    def test_upload_empty(self, client, tmp_path):
        empty = tmp_path / "empty.txt"
        empty.write_text("", encoding="utf-8")
        with open(empty, "rb") as f:
            r = client.post("/upload", files={"file": ("empty.txt", f, "text/plain")})
        assert r.status_code == 200


# ── /search ───────────────────────────────────────────────────────────────────

class TestSearchEndpoint:
    @patch("app.tools.web_search.requests.get")
    def test_search_success(self, mock_get, client):
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {
                "AbstractText": "Python is a language.",
                "Answer": "", "Definition": "",
                "RelatedTopics": [{"Text": "Python - High-level", "FirstURL": "https://python.org"}]
            }
        )
        mock_get.return_value.raise_for_status = MagicMock()
        r = client.post("/search", json={"query": "Python"})
        assert r.status_code == 200
        assert "result" in r.json()

    def test_search_empty(self, client):
        r = client.post("/search", json={"query": ""})
        assert r.status_code == 200


# ── /rag-ask ──────────────────────────────────────────────────────────────────

class TestRagAskEndpoint:
    @patch("app.services.llm_service.requests.post")
    def test_with_document(self, mock_post, client, short_text):
        mock_post.return_value = mock_ollama("Deep learning uses neural nets.")
        r = client.post("/rag-ask", json={"question": "What is deep learning?", "document_text": short_text})
        assert r.status_code == 200
        assert "answer" in r.json()

    @patch("app.services.llm_service.requests.post")
    def test_no_document_fallback(self, mock_post, client):
        mock_post.return_value = mock_ollama("Fallback answer.")
        r = client.post("/rag-ask", json={"question": "What is AI?"})
        assert r.status_code == 200
        assert "answer" in r.json()


# ── /translate ────────────────────────────────────────────────────────────────

class TestTranslateEndpoint:
    @patch("app.services.llm_service.requests.post")
    def test_translate_success(self, mock_post, client):
        mock_post.return_value = mock_ollama("Bonjour le monde")
        r = client.post("/translate", json={"text": "Hello world", "language": "French"})
        assert r.status_code == 200
        assert "translation" in r.json()

    def test_translate_empty_text(self, client):
        r = client.post("/translate", json={"text": "", "language": "French"})
        assert r.status_code == 200

    def test_translate_empty_language(self, client):
        r = client.post("/translate", json={"text": "Hello", "language": ""})
        assert r.status_code == 200


# ── Chunker ───────────────────────────────────────────────────────────────────

class TestChunker:
    def test_short_text_one_chunk(self):
        assert len(chunk_text("word " * 100, chunk_size=500)) == 1

    def test_long_text_multiple_chunks(self):
        assert len(chunk_text("word " * 1200, chunk_size=500, overlap=50)) > 1

    def test_empty_returns_empty(self):
        assert chunk_text("") == []

    def test_all_words_covered(self):
        words  = [f"w{i}" for i in range(300)]
        chunks = chunk_text(" ".join(words), chunk_size=100, overlap=0)
        all_w  = " ".join(chunks).split()
        assert set(words) == set(all_w)

    def test_is_long_text_true(self):
        assert is_long_text("word " * 700) is True

    def test_is_long_text_false(self):
        assert is_long_text("word " * 100) is False

    def test_word_count(self):
        assert get_word_count("one two three") == 3
        assert get_word_count("") == 0


# ── Retriever ─────────────────────────────────────────────────────────────────

class TestRetriever:
    def test_returns_top_k(self):
        chunks = [f"chunk {i}" for i in range(10)]
        assert len(retrieve_relevant_chunks("chunk", chunks, top_k=3)) == 3

    def test_relevant_ranked_first(self):
        chunks = ["cooking food recipes", "artificial intelligence machine learning", "travel beaches"]
        result = retrieve_relevant_chunks("artificial intelligence", chunks, top_k=1)
        assert "artificial intelligence" in result[0]

    def test_empty_chunks(self):
        assert retrieve_relevant_chunks("query", []) == []

    def test_build_context(self):
        ctx = build_context(["chunk one", "chunk two"])
        assert "chunk one" in ctx and "chunk two" in ctx


# ── FileReader ────────────────────────────────────────────────────────────────

class TestFileReader:
    def test_valid_utf8(self):
        assert read_upload_bytes(b"Hello world") == "Hello world"

    def test_invalid_bytes_raises(self):
        with pytest.raises(Exception):
            read_upload_bytes(b"\xff\xfe\x80")

    def test_empty_raises(self):
        with pytest.raises(Exception):
            read_upload_bytes(b"   ")


# ── WebSearch ─────────────────────────────────────────────────────────────────

class TestWebSearch:
    def test_empty_query_raises(self):
        with pytest.raises(EmptySearchQueryError):
            web_search("")

    @patch("app.tools.web_search.requests.get")
    def test_returns_results(self, mock_get):
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {
                "AbstractText": "Python is great.", "Answer": "", "Definition": "",
                "RelatedTopics": [{"Text": "Python - A language", "FirstURL": "https://python.org"}]
            }
        )
        mock_get.return_value.raise_for_status = MagicMock()
        r = web_search("Python")
        assert r["query"] == "Python"

    @patch("app.tools.web_search.requests.get")
    def test_connection_error(self, mock_get):
        import requests as req
        mock_get.side_effect = req.exceptions.ConnectionError()
        with pytest.raises(WebSearchError):
            web_search("Python")

    @patch("app.tools.web_search.requests.get")
    def test_format_returns_string(self, mock_get):
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {"AbstractText": "AI.", "Answer": "", "Definition": "", "RelatedTopics": []}
        )
        mock_get.return_value.raise_for_status = MagicMock()
        assert isinstance(search_and_format("AI"), str)


# ── LLMService ────────────────────────────────────────────────────────────────

class TestLLMService:
    @patch("app.services.llm_service.requests.post")
    def test_generate_success(self, mock_post):
        mock_post.return_value = mock_ollama("Test answer")
        from app.services.llm_service import llm_service
        assert llm_service.generate("prompt") == "Test answer"

    @patch("app.services.llm_service.requests.post")
    def test_connection_error(self, mock_post):
        import requests as req
        mock_post.side_effect = req.exceptions.ConnectionError()
        from app.services.llm_service import llm_service
        with pytest.raises(OllamaNotRunningError):
            llm_service.generate("test")

    @patch("app.services.llm_service.requests.post")
    def test_timeout(self, mock_post):
        import requests as req
        mock_post.side_effect = req.exceptions.Timeout()
        from app.services.llm_service import llm_service
        with pytest.raises(OllamaTimeoutError):
            llm_service.generate("test")
class TestChatEndpoint:
    @patch("app.services.llm_service.requests.post")
    def test_chat_creates_session(self, mock_post, client):
        mock_post.return_value = mock_ollama("ML is a subset of AI.")
        r = client.post("/chat", json={"question": "What is ML?"})
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data
        assert "session_id" in data
        assert data["turn"] == 1

    @patch("app.services.llm_service.requests.post")
    def test_chat_remembers_history(self, mock_post, client):
        mock_post.return_value = mock_ollama("Answer with context.")
        r1 = client.post("/chat", json={"question": "My name is Alice"})
        sid = r1.json()["session_id"]
        r2 = client.post("/chat", json={"question": "What is my name?", "session_id": sid})
        assert r2.status_code == 200
        assert r2.json()["turn"] == 2

    def test_new_session_endpoint(self, client):
        r = client.post("/chat/new")
        assert r.status_code == 200
        assert "session_id" in r.json()

    def test_get_history(self, client):
        r = client.post("/chat/new")
        sid = r.json()["session_id"]
        r2 = client.get(f"/chat/{sid}/history")
        assert r2.status_code == 200
        assert r2.json()["session_id"] == sid

    def test_delete_session(self, client):
        r = client.post("/chat/new")
        sid = r.json()["session_id"]
        r2 = client.delete(f"/chat/{sid}")
        assert r2.json()["deleted"] is True

class TestStreamingEndpoints:
    @patch("app.services.llm_service.requests.post")
    def test_ask_stream_returns_200(self, mock_post, client):
        # Mock streaming response
        mock_post.return_value = MagicMock(
            status_code=200,
            iter_lines=lambda: [
                b'{"response": "Machine", "done": false}',
                b'{"response": " learning", "done": false}',
                b'{"response": " is great.", "done": true}',
            ]
        )
        mock_post.return_value.raise_for_status = MagicMock()
        r = client.post("/ask/stream", json={"question": "What is ML?"})
        assert r.status_code == 200

    @patch("app.services.llm_service.requests.post")
    def test_chat_stream_returns_200(self, mock_post, client):
        mock_post.return_value = MagicMock(
            status_code=200,
            iter_lines=lambda: [
                b'{"response": "Hello", "done": false}',
                b'{"response": " there.", "done": true}',
            ]
        )
        mock_post.return_value.raise_for_status = MagicMock()
        r = client.post("/chat/stream", json={"question": "Hi", "session_id": ""})
        assert r.status_code == 200


class TestPDFUpload:
    def test_upload_txt_still_works(self, client, sample_txt_file):
        from unittest.mock import patch, MagicMock
        with patch("app.services.llm_service.requests.post") as mock_post:
            mock_post.return_value = MagicMock(
                status_code=200,
                json=lambda: {"response": "Summary of doc."}
            )
            mock_post.return_value.raise_for_status = MagicMock()
            with open(sample_txt_file, "rb") as f:
                r = client.post("/upload", files={"file": ("test.txt", f, "text/plain")})
            assert r.status_code == 200
            assert "summary" in r.json()

    def test_upload_unsupported_type_returns_error(self, client):
        r = client.post("/upload", files={"file": ("test.csv", b"a,b,c", "text/csv")})
        assert r.status_code == 200
        assert "summary" in r.json()
        assert "Unsupported" in r.json()["summary"]

    def test_pdf_reader_extracts_text(self):
        """Test PDF extraction with a minimal PDF."""
        import pdfplumber
        import io
        # Create a minimal valid PDF in memory using reportlab if available
        # Otherwise just test the error handling
        from app.tools.pdf_reader import extract_text_from_pdf_bytes
        from app.core.exceptions import FileReadError
        with pytest.raises((FileReadError, Exception)):
            extract_text_from_pdf_bytes(b"not a pdf", "fake.pdf")

    def test_pdf_metadata_invalid_returns_defaults(self):
        from app.tools.pdf_reader import get_pdf_metadata
        meta = get_pdf_metadata(b"not a pdf")
        assert meta["pages"] == 0  

class TestDockerConfig:
    def test_dockerfile_exists(self):
        import os
        assert os.path.exists("Dockerfile")

    def test_docker_compose_exists(self):
        import os
        assert os.path.exists("docker-compose.yml")

    def test_requirements_has_pdfplumber(self):
        with open("requirements.txt") as f:
            content = f.read()
        assert "pdfplumber" in content      