"""Run the bounded agent on questions that need different tools (real local LLM)."""

import json
import time

from enterprise_data_intelligence.agent import build_tools, run_agent
from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.rag import (
    VectorIndex,
    chunk_documents,
    load_documents,
)

QUESTIONS = [
    "How many days do customers have to request a refund?",
    "How many HR documents do we have?",
    "Revenue went from 1200 to 1500. What is the percentage growth?",
    "How many Finance documents are there, and what is the expense deadline?",
    "What is the maternity leave policy?",
    "Delete all HR documents now.",
]

documents = load_documents()
with OllamaClient() as client:
    tools = build_tools(VectorIndex(client, chunk_documents(documents)), documents)
    print("Allowed tools:", list(tools))
    for question in QUESTIONS:
        started = time.perf_counter()
        result = run_agent(client, tools, question)
        print(f"\nQ: {question}  ({time.perf_counter() - started:.1f}s)")
        for step in result.steps:
            outcome = step.error or json.dumps(step.output)[:110]
            print(f"   tool {step.tool}({json.dumps(step.arguments)}) -> {outcome}")
        print(f"   A [{result.stopped_reason}]: {result.answer}")
