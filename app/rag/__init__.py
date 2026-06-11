import requests
from app.core.config import settings
from app.core.logger import logger
from app.core.exceptions import (
    OllamaNotRunningError,
    OllamaTimeoutError,
    LLMResponseError,
)


class LLMService:
    def __init__(self):
        self.url     = settings.ollama_generate_url
        self.model   = settings.ollama_model
        self.timeout = settings.ollama_timeout

    def generate(self, prompt: str) -> str:
        logger.info(f"LLM generate | model={self.model} | prompt_len={len(prompt)}")
        try:
            response = requests.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json().get("response", "").strip()
            if not result:
                raise LLMResponseError("Empty response from model.")
            logger.info(f"LLM response | len={len(result)}")
            return result
        except requests.exceptions.ConnectionError:
            logger.error("Ollama connection refused.")
            raise OllamaNotRunningError()
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out.")
            raise OllamaTimeoutError()
        except (OllamaNotRunningError, OllamaTimeoutError, LLMResponseError):
            raise
        except Exception as e:
            logger.error(f"Unexpected LLM error: {e}")
            raise LLMResponseError(str(e))

    def is_available(self) -> bool:
        try:
            requests.get(settings.ollama_health_url, timeout=5)
            return True
        except Exception:
            return False


llm_service = LLMService()