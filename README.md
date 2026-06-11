# AI Research Assistant

A fully local, agent-based AI research assistant built with Python, FastAPI, Ollama, and Qwen2.5. No API keys. No cloud. Runs 100% on your machine.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![Ollama](https://img.shields.io/badge/Ollama-local-orange.svg)](https://ollama.com)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](https://docker.com)
[![Tests](https://img.shields.io/badge/Tests-43%20passing-brightgreen.svg)]()

---

## Features

- Chat with memory — multi-turn conversations with session history
- Streaming responses — text appears word by word like ChatGPT
- RAG pipeline — automatic chunking for long documents
- PDF support — upload and summarize PDF files
- Web search — DuckDuckGo search with AI synthesis
- Translation — translate text to any language
- 100% local — no API keys, no cloud, no data leaves your machine

---

## Tech Stack

| Layer      | Technology                              |
|------------|-----------------------------------------|
| LLM        | Qwen2.5 via Ollama (local)              |
| Backend    | Python 3.11, FastAPI, Uvicorn           |
| Agent      | Custom ResearchAgent with tool routing  |
| RAG        | Custom chunker + keyword retriever      |
| PDF        | pdfplumber                              |
| Search     | DuckDuckGo Instant Answer API           |
| Frontend   | HTML5, CSS3, Vanilla JavaScript         |
| Tests      | pytest, FastAPI TestClient, mock        |
| Container  | Docker, docker-compose                  |

---

## Quick Start — Docker (Recommended)

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)

### Run with one command
```bash
docker-compose up --build
```

This will:
1. Start Ollama LLM server
2. Pull the Qwen2.5:1.5b model automatically
3. Start the FastAPI backend
4. Expose the API at http://localhost:8000

Then open `frontend/index.html` in your browser.

---

## Quick Start — Local (Without Docker)

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com)

```bash
# 1. Clone the repo
git clone https://github.com/Anushka-kumari22/AI-AGENT.git
cd AI-AGENT

# 2. Start Ollama and pull model
ollama pull qwen2.5:1.5b
ollama serve

# 3. Create virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux

# 4. Install dependencies
pip install -r requirements.txt

# 5. Start backend
uvicorn app.main:app --reload

# 6. Open frontend
# Open frontend/index.html with Live Server in VS Code
```

---

## Project Structure
AI-AGENT/
├── app/
│   ├── agent/
│   │   ├── prompts.py           # All LLM prompt templates
│   │   └── research_agent.py    # Orchestration brain
│   ├── core/
│   │   ├── config.py            # Settings from .env
│   │   ├── exceptions.py        # Custom exceptions
│   │   └── logger.py            # Centralised logging
│   ├── memory/
│   │   └── chat_store.py        # In-memory session store
│   ├── rag/
│   │   ├── chunker.py           # Word-level chunking
│   │   └── retriever.py         # Keyword retrieval
│   ├── services/
│   │   └── llm_service.py       # Ollama communication
│   ├── tools/
│   │   ├── file_reader.py       # TXT file reading
│   │   ├── pdf_reader.py        # PDF extraction
│   │   ├── summarizer.py        # Summarization tool
│   │   └── web_search.py        # DuckDuckGo search
│   ├── api.py                   # FastAPI routes
│   └── main.py                  # Entry point
├── frontend/
│   └── index.html               # 6-tab UI
├── tests/
│   ├── conftest.py              # Shared fixtures
│   └── test_agent.py            # Full test suite
├── Dockerfile
├── docker-compose.yml
├── docker-compose.dev.yml
├── requirements.txt
└── .env

---

## API Endpoints

| Method | Endpoint          | Description                        |
|--------|-------------------|------------------------------------|
| GET    | `/`               | API info                           |
| GET    | `/health`         | Ollama status                      |
| POST   | `/ask`            | One-shot Q&A                       |
| POST   | `/ask/stream`     | Streaming Q&A                      |
| POST   | `/summarize`      | Summarize text (RAG for long docs) |
| POST   | `/upload`         | Upload .txt or .pdf and summarize  |
| POST   | `/search`         | DuckDuckGo web search              |
| POST   | `/translate`      | Translate to any language          |
| POST   | `/chat`           | Chat with memory                   |
| POST   | `/chat/stream`    | Streaming chat with memory         |
| POST   | `/chat/new`       | Create new chat session            |
| GET    | `/chat/{id}/history` | Get session history            |
| DELETE | `/chat/{id}`      | Delete session                     |
| POST   | `/rag-ask`        | RAG-based Q&A                      |

---

## Run Tests

```bash
pytest tests/ -v
# 43+ tests, all mocked — no Ollama needed
```

---

## Roadmap

- [x] Q&A with streaming
- [x] Chat with memory
- [x] RAG pipeline
- [x] PDF support
- [x] Web search
- [x] Translation
- [x] Docker setup
- [ ] Model switcher
- [ ] Vector RAG (ChromaDB)
- [ ] Usage dashboard