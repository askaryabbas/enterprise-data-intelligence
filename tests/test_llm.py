import json

import httpx
import pytest
from pydantic import BaseModel

from ai_engineering.llm import LLMError, OllamaClient


class Answer(BaseModel):
    department: str


def fake_ollama(content: str) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is False and body["messages"][0]["role"] == "user"
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 12,
                "eval_count": 5,
                "eval_duration": 500_000_000,
            },
        )

    return httpx.MockTransport(handler)


def test_chat_parses_content_and_token_counts() -> None:
    client = OllamaClient(transport=fake_ollama("Hello"))
    result = client.chat([{"role": "user", "content": "hi"}], temperature=0)
    assert result.content == "Hello"
    assert (result.prompt_tokens, result.output_tokens) == (12, 5)
    assert result.tokens_per_second == pytest.approx(10.0)


def test_structured_output_is_validated() -> None:
    client = OllamaClient(transport=fake_ollama('{"department": "HR"}'))
    assert (
        client.structured([{"role": "user", "content": "x"}], Answer).department == "HR"
    )


def test_invalid_structured_output_raises() -> None:
    client = OllamaClient(transport=fake_ollama("not json"))
    with pytest.raises(LLMError, match="validation"):
        client.structured([{"role": "user", "content": "x"}], Answer)
