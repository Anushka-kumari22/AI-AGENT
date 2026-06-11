class ResearchAssistantError(Exception):
    pass

class OllamaNotRunningError(ResearchAssistantError):
    def __init__(self):
        super().__init__("Ollama is not running. Start it with: ollama serve")

class OllamaTimeoutError(ResearchAssistantError):
    def __init__(self):
        super().__init__("Ollama request timed out.")

class LLMResponseError(ResearchAssistantError):
    def __init__(self, detail: str = ""):
        super().__init__(f"LLM returned an invalid response. {detail}".strip())

class FileReadError(ResearchAssistantError):
    pass

class EmptyFileError(ResearchAssistantError):
    def __init__(self, filename: str = ""):
        super().__init__(f"File '{filename}' is empty." if filename else "Uploaded file is empty.")

class UnsupportedFileTypeError(ResearchAssistantError):
    def __init__(self, ext: str):
        super().__init__(f"Unsupported file type '{ext}'. Only .txt supported.")

class WebSearchError(ResearchAssistantError):
    pass

class EmptySearchQueryError(ResearchAssistantError):
    def __init__(self):
        super().__init__("Search query cannot be empty.")

class AgentError(ResearchAssistantError):
    pass

class EmptyInputError(ResearchAssistantError):
    def __init__(self, field: str = "input"):
        super().__init__(f"'{field}' cannot be empty.")

class UnsupportedFileTypeError(ResearchAssistantError):
    def __init__(self, ext: str):
        super().__init__(f"Unsupported file type '{ext}'. Only .txt and .pdf are supported.")