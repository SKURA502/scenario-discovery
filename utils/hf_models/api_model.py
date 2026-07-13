from abc import ABC, abstractmethod
import time


class BaseModel(ABC):
    """Abstract interface for models used by judges."""

    @abstractmethod
    def query(self, prompt: str, maintain_history: bool = False) -> str:
        """Send a prompt and return the model's text response."""
        raise NotImplementedError


class APIModel(BaseModel):
    """OpenAI-compatible REST API model (uses requests, no openai package needed)."""

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key  = api_key
        self.base_url = base_url.rstrip("/")
        self.model    = model

    def query(self, prompt: str, maintain_history: bool = False) -> str:
        import requests
        url     = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "temperature": 0.0,
        }
        for attempt in range(3):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=60)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except Exception:
                if attempt < 2:
                    time.sleep(2 ** attempt)
        return ""
