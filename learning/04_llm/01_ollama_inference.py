"""Real local LLM inference: messages, sampling, tokens, streaming, structure, failure."""

import sys
import time
from typing import Literal

from pydantic import BaseModel, Field

from enterprise_data_intelligence.llm import LLMError, OllamaClient

client = OllamaClient()
POLICY = "Customers can request a refund within 30 days."

print("== 1. Messages: system sets behaviour, user asks ==")
messages = [
    {"role": "system", "content": "You are a concise HR assistant. One sentence."},
    {"role": "user", "content": "What is a paid leave policy?"},
]
result = client.chat(messages, temperature=0, seed=7)
print(result.content)
print(
    f"prompt_tokens={result.prompt_tokens} output_tokens={result.output_tokens} "
    f"speed={result.tokens_per_second:.1f} tok/s"
)

print("\n== 2. Sampling: temperature 0 is repeatable, 1.2 varies ==")
prompt = [{"role": "user", "content": "Give a 3-word name for an HR chatbot."}]
for temperature in (0.0, 0.0, 1.2, 1.2):
    reply = client.chat(prompt, temperature=temperature, num_predict=12)
    print(f"T={temperature}: {reply.content.strip()}")

print("\n== 3. Streaming: tokens arrive as they are generated ==")
started = time.perf_counter()
first_token_at = None
for piece in client.stream(
    [{"role": "user", "content": "In two sentences, why use MFA?"}], temperature=0
):
    first_token_at = first_token_at or time.perf_counter()
    sys.stdout.write(piece)
    sys.stdout.flush()
total = time.perf_counter() - started
print(f"\n[time to first token {first_token_at - started:.2f}s, total {total:.2f}s]")


print("\n== 4. Structured output validated by Pydantic ==")


class TicketTriage(BaseModel):
    department: Literal["HR", "Finance", "IT", "Customer Support"]
    priority: Literal["low", "medium", "high"]
    summary: str = Field(max_length=120)


ticket = "I was charged twice for my order 18 days ago and want my money back."
triage = client.structured(
    [
        {"role": "system", "content": f"Classify support tickets. Policy: {POLICY}"},
        {"role": "user", "content": ticket},
    ],
    TicketTriage,
    temperature=0,
)
print(repr(triage))

print("\n== 5. Failures are explicit errors, not silent fallbacks ==")
for label, bad_client in [
    ("missing model", OllamaClient(model="no-such-model:1b")),
    ("server down", OllamaClient(base_url="http://localhost:9", timeout=2)),
]:
    try:
        bad_client.chat(prompt)
    except LLMError as error:
        print(f"{label}: {str(error)[:90]}")
