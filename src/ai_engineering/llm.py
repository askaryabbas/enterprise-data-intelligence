"""Minimal client for a local Ollama server using its REST API directly."""

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeVar

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from ai_engineering.exceptions import EDIError

DEFAULT_URL = os.getenv("EDI_OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("EDI_CHAT_MODEL", "qwen2.5:7b")
DEFAULT_EMBED_MODEL = os.getenv("EDI_EMBED_MODEL", "nomic-embed-text")

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(EDIError):
    """Raised when the local model cannot produce a usable response."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    prompt_tokens: int
    output_tokens: int
    seconds: float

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

    def _payload(self, messages: list[Message], stream: bool, **options) -> dict:
        payload = {"model": self.model, "messages": messages, "stream": stream}
        fmt = options.pop("format", None)
        if fmt is not None:
            payload["format"] = fmt
        payload["options"] = options  # temperature, top_p, top_k, seed, num_predict
        return payload

    def chat(self, messages: list[Message], **options) -> ChatResult:
        try:
            response = self.http.post(
                "/api/chat", json=self._payload(messages, False, **options)
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise LLMError(f"Ollama returned {error.response.text}") from error
        except httpx.HTTPError as error:
            raise LLMError(f"Cannot reach Ollama: {error!r}") from error
        data = response.json()
        return ChatResult(
            content=data["message"]["content"],
            prompt_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=data.get("eval_duration", 0) / 1e9,  # nanoseconds -> seconds
        )

    def stream(self, messages: list[Message], **options) -> Iterator[str]:
        payload = self._payload(messages, True, **options)
        try:
            with self.http.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():  # one JSON object per line
                    chunk = json.loads(line)
                    if chunk.get("done"):
                        return
                    yield chunk["message"]["content"]
        except httpx.HTTPError as error:
            raise LLMError(f"Streaming failed: {error!r}") from error

    def embed(self, texts: list[str], model: str = DEFAULT_EMBED_MODEL) -> np.ndarray:
        try:
            response = self.http.post(
                "/api/embed", json={"model": model, "input": texts}
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise LLMError(f"Embedding failed: {error!r}") from error
        vectors = np.array(response.json()["embeddings"], dtype=np.float32)
        if vectors.shape[0] != len(texts):
            raise LLMError(f"Expected {len(texts)} embeddings, got {vectors.shape[0]}")
        return vectors  # shape (len(texts), embedding_dim)

    def structured(
        self, messages: list[Message], schema: type[SchemaT], **options
    ) -> SchemaT:
        result = self.chat(messages, format=schema.model_json_schema(), **options)
        try:
            return schema.model_validate_json(result.content)  # never trust raw output
        except ValidationError as error:
            raise LLMError(f"Model output failed validation: {error}") from error
