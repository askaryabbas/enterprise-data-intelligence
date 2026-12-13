"""Minimal client for a local Ollama server using its REST API directly."""

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from enterprise_data_intelligence.exceptions import EDIError

DEFAULT_URL = os.getenv("EDI_OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("EDI_CHAT_MODEL", "qwen2.5:7b")
DEFAULT_EMBED_MODEL = os.getenv("EDI_EMBED_MODEL", "nomic-embed-text")

Message = dict[str, Any]  # {"role": "system"|"user"|"assistant"|"tool", ...}
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(EDIError):
    """Raised when the local model cannot produce a usable response."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    prompt_tokens: int
    output_tokens: int
    seconds: float
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.seconds if self.seconds else 0.0


class OllamaClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_URL,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,  # injectable for tests
    ):
        self.model = model
        self.http = httpx.Client(
            base_url=base_url, timeout=timeout, transport=transport
        )

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _payload(self, messages: list[Message], stream: bool, **options) -> dict:
        payload = {"model": self.model, "messages": messages, "stream": stream}
        for key in ("format", "tools"):  # top-level fields, not sampling options
            value = options.pop(key, None)
            if value is not None:
                payload[key] = value
        payload["options"] = options  # temperature, top_p, top_k, seed, num_predict
        return payload

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self.http.post(path, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as error:
            raise LLMError(f"Ollama returned {error.response.text}") from error
        except httpx.HTTPError as error:
            raise LLMError(f"Cannot reach Ollama: {error!r}") from error
        except ValueError as error:  # body is not JSON
            raise LLMError(f"Ollama returned invalid JSON: {error}") from error
        if not isinstance(data, dict):
            raise LLMError(f"Unexpected Ollama response type: {type(data).__name__}")
        return data

    def chat(self, messages: list[Message], **options) -> ChatResult:
        data = self._post("/api/chat", self._payload(messages, False, **options))
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise LLMError(f"Malformed chat response: {str(data)[:200]}")
        return ChatResult(
            content=message["content"],
            prompt_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=data.get("eval_duration", 0) / 1e9,  # nanoseconds -> seconds
            tool_calls=message.get("tool_calls") or [],
        )

    def stream(self, messages: list[Message], **options) -> Iterator[str]:
        payload = self._payload(messages, True, **options)
        try:
            with self.http.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():  # one JSON object per line
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("done"):
                        return
                    yield chunk["message"]["content"]
        except httpx.HTTPError as error:
            raise LLMError(f"Streaming failed: {error!r}") from error
        except (ValueError, KeyError, TypeError) as error:
            raise LLMError(f"Malformed stream chunk: {error!r}") from error

    def embed(self, texts: list[str], model: str = DEFAULT_EMBED_MODEL) -> np.ndarray:
        if not texts:
            raise ValueError("texts must not be empty")
        data = self._post("/api/embed", {"model": model, "input": texts})
        try:
            vectors = np.array(data["embeddings"], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as error:
            raise LLMError(f"Malformed embedding response: {error!r}") from error
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise LLMError(f"Expected {len(texts)} embeddings, got {vectors.shape}")
        return vectors  # shape (len(texts), embedding_dim)

    def structured(
        self, messages: list[Message], schema: type[SchemaT], **options
    ) -> SchemaT:
        result = self.chat(messages, format=schema.model_json_schema(), **options)
        try:
            return schema.model_validate_json(result.content)  # never trust raw output
        except ValidationError as error:
            raise LLMError(f"Model output failed validation: {error}") from error
