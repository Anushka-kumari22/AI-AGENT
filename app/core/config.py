import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
load_dotenv()
import os
from dataclasses import dataclass, field

@dataclass
class Settings:
    ollama_base_url:    str  = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model:       str  = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5"))
    ollama_timeout:     int  = field(default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT", "120")))
    rag_chunk_size:     int  = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "500")))
    rag_overlap:        int  = field(default_factory=lambda: int(os.getenv("RAG_OVERLAP", "50")))
    rag_top_k:          int  = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "3")))
    rag_long_threshold: int  = field(default_factory=lambda: int(os.getenv("RAG_LONG_THRESHOLD", "600")))
    search_max_results: int  = field(default_factory=lambda: int(os.getenv("SEARCH_MAX_RESULTS", "5")))
    search_timeout:     int  = field(default_factory=lambda: int(os.getenv("SEARCH_TIMEOUT", "10")))
    api_host:           str  = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port:           int  = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    cors_origins:       list = field(default_factory=list)

    def __post_init__(self):
        raw = os.getenv("CORS_ORIGINS", "*")
        self.cors_origins = [o.strip() for o in raw.split(",")] if raw != "*" else ["*"]

    @property
    def ollama_generate_url(self) -> str:
        return f"{self.ollama_base_url}/api/generate"

    @property
    def ollama_health_url(self) -> str:
        return self.ollama_base_url


settings = Settings()