"""Chat providers for the local demo. Credentials never enter the messages."""

import os
from typing import Protocol

import httpx


# Ollama's JSON mode alone also accepts misplaced or missing excerpt fields.
EXCERPT_SCHEMA = {
    "type": "object",
    "properties": {
        "excerpts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["excerpts"],
    "additionalProperties": False,
}


class LLMError(RuntimeError):
    """Provider configuration or inference failed."""


class LLM(Protocol):
    def generate(self, system: str, user: str) -> str: ...


class ChatProvider:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        if self.provider not in {"ollama", "openai"}:
            raise LLMError("Set LLM_PROVIDER to ollama or openai.")
        local = self.provider == "ollama"
        self.model = os.getenv("LLM_MODEL", "qwen2.5:3b" if local else "").strip()
        self.base_url = os.getenv(
            "LLM_BASE_URL", "http://127.0.0.1:11434" if local else ""
        ).strip().rstrip("/")
        if not self.model or not self.base_url:
            raise LLMError("Set LLM_MODEL and LLM_BASE_URL for the selected provider.")

    def generate(self, system: str, user: str) -> str:
        ollama = self.provider == "ollama"
        endpoint = "/api/chat" if ollama else "/chat/completions"
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {}
        if ollama:
            payload.update(format=EXCERPT_SCHEMA, options={"temperature": 0})
        else:
            key = os.getenv("LLM_API_KEY", "").strip()
            if key:
                headers["Authorization"] = f"Bearer {key}"

        try:
            response = httpx.post(
                self.base_url + endpoint, json=payload, headers=headers, timeout=120
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            hint = "Check LLM_API_KEY." if status in (401, 403) else "Check LLM_MODEL and LLM_BASE_URL."
            raise LLMError(f"{self.provider} returned HTTP {status}. {hint}") from None
        except (httpx.RequestError, httpx.InvalidURL) as exc:
            hint = "Start Ollama and check LLM_BASE_URL." if ollama else "Check LLM_BASE_URL and the server."
            raise LLMError(f"Cannot reach {self.provider} ({type(exc).__name__}). {hint}") from None

        try:
            data = response.json()
            message = data["message"] if ollama else data["choices"][0]["message"]
            content = message["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError(f"Unexpected response from {self.provider}. Check LLM_BASE_URL.") from None
        if not isinstance(content, str) or not content.strip():
            raise LLMError(f"{self.provider} returned no answer.")
        return content
