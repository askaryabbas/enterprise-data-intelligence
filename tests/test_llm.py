import json

import httpx
import pytest
from pydantic import BaseModel

from enterprise_data_intelligence.llm import LLMError, OllamaClient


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


def raw_transport(status: int, body: bytes) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(status, content=body))


@pytest.mark.parametrize(
    "body",
    [b"not json", b"[1, 2]", b'{"done": true}', b'{"message": {"content": 5}}'],
)
def test_malformed_chat_responses_raise_llm_error(body: bytes) -> None:
    with OllamaClient(transport=raw_transport(200, body)) as client:
        with pytest.raises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])


def test_malformed_embedding_response_raises_llm_error() -> None:
    with OllamaClient(transport=raw_transport(200, b'{"embeddings": "x"}')) as client:
        with pytest.raises(LLMError):
            client.embed(["text"])


def test_client_closes_http_connection() -> None:
    with OllamaClient(transport=fake_ollama("x")) as client:
        pass
    assert client.http.is_closed
