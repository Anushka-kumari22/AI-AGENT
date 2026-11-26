<div align="center">

# 🔬 AI-AGENT: Privacy-First Local RAG Research Workspace

**Upload PDFs, scans and images. Ask questions. Get answers with numbered citations that open the exact source page.**
Runs 100% on your machine. No API keys. No cloud. No cost.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5-000000)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6F00)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-230%2B%20offline-brightgreen)
![License](https://img.shields.io/badge/data-never%20leaves%20your%20machine-blueviolet)

</div>

---

## ✨ Why this project

Most "chat with your PDF" demos stop at a prompt and a vector store. This one is built around three questions a real user (and a reviewer) would ask:

| Question | How this project answers it |
|---|---|
| **Can I trust the answer?** | Every claim carries a numbered citation. A checker flags fabricated citation numbers, and each citation opens the original PDF at the cited page. |
| **Does it work on messy documents?** | OCR for scanned PDFs and images, plus table reconstruction that keeps numbers next to their column names. |
| **How good is it, actually?** | A built-in benchmark measures retrieval and answer quality across five retrieval strategies, instead of relying on impressions. |

---

## 🚀 Features

**Document workspace** (`/library-ui`)
- 📄 Upload PDF, TXT, PNG, JPG (several at once) into named **collections**
- 💬 Ask across everything, one collection, or chosen documents, with **numbered citations**
- 🔗 Click a citation to open the **original PDF at the exact page**
- 🏷️ Source badges: `OCR` for pages read by OCR, `TABLE` for table chunks
- 🔍 Search without the LLM to inspect exactly what is retrieved
- ⚖️ **Compare 2 to 6 documents**: one paragraph per document plus a "Differences" section
- ⏳ **Background ingestion** with progress bars, cancel, and automatic rollback on failure
- 🎛️ Choose search mode (dense / BM25 / hybrid), reranking, and per-document balancing

**Assistant** (original features, still included)
- Streaming chat with memory, summarisation, translation, DuckDuckGo web search, runtime model switching (Qwen2.5, Phi-3, Llama 3.1, TinyLlama)

---

## 🧠 How it works

```mermaid
flowchart LR
    A[Upload<br/>PDF / image / txt] --> B[Validate + SHA-256 dedupe]
    B --> C[Background job]
    C --> D{Page type}
    D -->|digital| E[pdfplumber text]
    D -->|scanned / image| F[RapidOCR]
    D -->|has table| G[Table reconstruction]
    E --> H[Chunk + embed<br/>MiniLM, 384-d]
    F --> H
    G --> H
    H --> I[(ChromaDB)]

    Q[Question] --> R[Hybrid retrieval<br/>Dense + BM25 + RRF]
    I --> R
    R --> S[Optional cross-encoder rerank]
    S --> T[Qwen2.5 via Ollama<br/>answer with citations]
    T --> U[Citation checker]
    U --> V[Answer + open-at-page links]
```

### Retrieval modes

| Mode | Idea | Strong at | Weak at |
|---|---|---|---|
| **Dense** | Embedding cosine similarity | Paraphrase, meaning | Exact names, numbers, codes |
| **BM25** | Keyword ranking, written from scratch | Exact terms | Synonyms |
| **Hybrid** | Both, merged with Reciprocal Rank Fusion (`Σ 1/(60+rank)`) | Both | Slightly slower |

An optional cross-encoder (`ms-marco-MiniLM-L-6-v2`) can rerank the candidates.

### Table extraction
- **Ruled tables** through pdfplumber's table finder
- **LaTeX "booktabs" tables** (horizontal rules only, the typical paper style) through a custom detector that finds rules, infers columns from whitespace gaps, and rebuilds rows from word positions
- Each row is stored with its headers so numbers stay meaningful:

```
Table 2: Accuracy on ImageNet (page 1). Columns: Model | Top-1 accuracy | Params (M)
Model: ResNet-50 | Top-1 accuracy: 76.1 | Params (M): 25.6
```
- Chose pdfplumber over PyMuPDF's table finder after PyMuPDF garbled numbers (`76.1` became `761` and a stray `.`)

### Trustworthy answers
The model may only answer from numbered retrieved passages, and must say *"I could not find this in the documents."* otherwise. A citation checker reports which numbers were cited, which were **invalid** (not in the source list), and whether an answer had no citations at all.

---

## 📊 Evaluation

A RAGAS-style benchmark (the `ragas` package is not used, since it needs a strong API-based judge model):

- **Data:** two fictional, deliberately similar reports (Project Lantern and Project Ember), so the model cannot answer from memory. 20 questions with gold file and page.
- **Retrieval metrics (no LLM):** hit@1, hit@k, MRR
- **Answer metrics (local LLM as judge):** correctness, faithfulness, citation support, token F1, citation validity
- **Compared strategies:** original keyword retriever, dense, BM25, hybrid, hybrid + reranker

Run it:

```bash
python -m app.eval.runner      # writes eval/results/latest.md and latest.json
```

**Results** (n = 20, so one question equals 5 points):

| Strategy | hit@1 | hit@k | MRR |
|---|---|---|---|
| Keyword (baseline) | _fill in_ | _fill in_ | _fill in_ |
| Dense | _fill in_ | _fill in_ | _fill in_ |
| BM25 | _fill in_ | _fill in_ | _fill in_ |
| Hybrid (RRF) | _fill in_ | _fill in_ | _fill in_ |
| Hybrid + rerank | _fill in_ | _fill in_ | _fill in_ |

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| LLM | Qwen2.5 (1.5B default) via **Ollama**, switchable at runtime |
| Backend | Python 3.12, **FastAPI**, Uvicorn, Server-Sent Events |
| Retrieval | **ChromaDB**, sentence-transformers (`all-MiniLM-L6-v2`), hand-written **BM25**, Reciprocal Rank Fusion, optional cross-encoder |
| Documents | pdfplumber, PyMuPDF, **RapidOCR** (PaddleOCR models on ONNX Runtime) |
| Jobs | Thread pool by default; optional Redis + Celery queue |
| Frontend | HTML, CSS, vanilla JavaScript |
| Quality | pytest (mocked LLM, offline hash embedder), Docker |

---

## ⚡ Quick start

**Prerequisites:** Python 3.12, [Ollama](https://ollama.com/)

```bash
# 1. Clone
git clone https://github.com/Anushka-kumari22/AI-AGENT.git
cd AI-AGENT

# 2. Start Ollama and pull the model
ollama pull qwen2.5:1.5b
ollama serve

# 3. Virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 4. Install and run
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open:
- **Document workspace:** http://localhost:8000/library-ui
- **Interactive API docs:** http://localhost:8000/docs

**Docker:** `docker-compose up --build`

> Works in GitHub Codespaces too. The workspace page uses relative URLs, so no address changes are needed.

---

## 🔌 API overview

| Area | Routes |
|---|---|
| Assistant | `/ask`, `/ask/stream`, `/summarize`, `/upload`, `/search`, `/rag-ask`, `/translate` |
| Chat | `/chat`, `/chat/stream`, `/chat/new`, `/chat/{id}/history` |
| Models | `/models`, `/models/switch`, `/models/active` |
| Library upload | `POST /library/upload`, `POST /library/upload-async` (returns `202` and a job id) |
| Jobs | `GET /library/jobs`, `GET /library/jobs/{id}`, `POST /library/jobs/{id}/cancel` |
| Library content | `/library/docs`, `/library/collections`, `/library/file/{id}` |
| Library AI | `POST /library/search`, `/library/ask`, `/library/compare` |

Errors are explicit: `400` bad input, `404` not found, `409` embedder mismatch, `413` too large, `503` Ollama down, `504` Ollama timeout.

---

## 🏗️ Architecture

```
app/
├── api.py, main.py        entry point and assistant routes
├── library.py             document-library routes
├── jobs.py                ingestion + thread job manager
├── celery_app.py, queue_jobs.py   optional Redis/Celery queue
├── agent/                 prompts and ResearchAgent
├── core/                  config, exceptions, logging
├── services/llm_service.py   the only code that talks to Ollama
├── rag/                   embedder, vector store, OCR, tables, hybrid search,
│                          citations, compare, chunker, cancel, file store
├── tools/                 file/PDF readers, summariser, web search
└── eval/                  corpus, metrics, LLM judge, runner
frontend/                  assistant page + library workspace
tests/                     offline test suite
```

**Design principles:** thin routes over a layered core, one place for LLM calls, a swappable embedder (a deterministic hash embedder lets every test run offline), and every slow step reports progress and fails safely.

---

## 🧪 Testing

```bash
pytest tests/ -v    # about 20 seconds, no network, no Ollama needed
```

230+ tests run fully offline (hash embedder, mocked LLM). They cover the API, citations, OCR, hybrid search, collections and comparison, background jobs (including a deliberately crashed embedding batch that must leave the store empty), table detection on PDFs drawn with known geometry, and a benchmark integrity check that every gold page really contains its answer.

---

## 🧩 Engineering highlights

- **Atomic ingestion:** if a job fails or is cancelled, every chunk already written is removed
- **Content-hash dedupe:** identical files skip OCR and embedding entirely
- **Early validation:** type, size (100 MB default), empty files and collection names are rejected before any slow work
- **Cancellation:** running jobs stop at the next page or embedding batch
- **Real bugs found and fixed through tests:** stale search index after moving a document; a multi-process failure where Chroma's file mode let the API list a document the worker had stored but could not search it (fixed by running Chroma as its own server)
- **Optional durable queue:** `JOB_BACKEND=celery` switches to Redis + Celery with no change to HTTP routes

---

## ⚠️ Honest limitations

- Quality with the real embedder, reranker and Ollama answers depends on your machine; run the benchmark and judge from your own numbers
- Table extraction improves **structure**, not a measured accuracy gain; it does not handle unruled, rotated or scanned tables
- `qwen2.5:1.5b` can skip citations or write weak comparisons; a larger Ollama model helps
- The citation checker verifies a cited source **exists**, not that it **supports** the claim (the benchmark's citation-support metric covers that)
- OCR is English and Chinese only; quality drops on poor scans
- Single user: no authentication, rate limiting or per-user separation
- Thread-based jobs are lost on API restart; the Redis/Celery queue is optional and needs Redis, Chroma server, worker and API running together
- Changing the embedder requires deleting `chroma_db` and re-uploading (the app detects the mismatch)

---

## 🗺️ Roadmap

- [x] Streaming chat, summarise, translate, web search, model switcher, Docker
- [x] Real embeddings + ChromaDB library
- [x] Numbered citations, citation checker, open-at-page
- [x] Evaluation harness and benchmark corpus
- [x] OCR for scans and images
- [x] Hybrid search (BM25 + RRF) and optional reranking
- [x] Collections, scoped search, document comparison
- [x] Background ingestion with progress, cancel, rollback, dedupe
- [x] Table extraction
- [x] Optional Redis + Celery queue
- [ ] Tune fusion constant and candidate pool from benchmark results
- [ ] Authentication and per-user separation
- [ ] Cloud deployment and observability
- [ ] Indic-language OCR and larger model support

---

## ⚙️ Configuration

Key environment variables (set in `.env`):

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Local model |
| `EMBEDDER` | `sbert` | `hash` = offline stand-in for tests |
| `SEARCH_MODE` / `RERANK` | `dense` / `0` | Default retrieval behaviour |
| `OCR_ENABLED`, `OCR_DPI`, `OCR_MAX_PAGES` | `1`, `200`, `60` | OCR |
| `TABLES_ENABLED` | `1` | Table extraction |
| `MAX_UPLOAD_MB` | `100` | Upload limit |
| `JOB_BACKEND` | `thread` | `celery` for the Redis queue |
| `CHROMA_DIR` | `chroma_db` | Database and stored originals |

---

<div align="center">

**Built by [Anushka Kumari](https://github.com/Anushka-kumari22)** · CSE (Data Science), class of 2027

*If you are hiring for ML, applied science or backend roles, I'd love to talk about the design decisions behind this project.*

</div>