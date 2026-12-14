"""Evaluate RAG and the agent against labelled questions using the real local models."""

import argparse
import time

from enterprise_data_intelligence.agent import build_tools, run_agent
from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.rag import (
    Retriever,
    answer,
    load_corpus,
)
from enterprise_data_intelligence.vector_store import open_index

# (question, expected source id or None for "must refuse", acceptable facts)
RAG_CASES = [
    ("How many days do I have to request a refund?", 102, ("30",)),
    ("How much annual leave do employees get?", {101, 201}, ("20",)),
    ("How many days a week can I work remotely?", {104, 201}, ("two", "2")),
    ("What is the deadline for submitting expenses?", {107, 202}, ("15",)),
    (
        "Is multi-factor authentication required?",
        {103, 203},
        ("mandatory", "required", "yes"),
    ),
    ("What must new employees complete?", {108, 201}, ("orientation",)),
    ("What is the maternity leave policy?", {110, 201}, ("12 weeks",)),
    ("What is the hotel limit per night in London?", 202, ("350",)),
    ("How many leave days can be carried over?", 201, ("5", "five")),
    ("What is the minimum password length?", 203, ("14",)),
    ("How fast must a lost laptop be reported?", 203, ("1 hour", "one hour")),
    ("What is the pet insurance policy?", None, ()),
    ("How many sick days do employees get?", None, ()),  # near-miss: scores 0.77
    ("How do I book business travel?", None, ()),  # near-miss: scores 0.72
    ("What is the capital of France?", None, ()),
]

# (question, tools that must be used, facts the answer must contain)
AGENT_CASES = [
    ("How many HR documents do we have?", {"get_department_document_count"}, ("5",)),
    ("What is the refund window?", {"search_documents"}, ("30",)),
    (
        "Revenue went from 1200 to 1500. What is the percentage growth?",
        {"calculate_business_metrics"},
        ("25",),
    ),
    (
        "How many Finance documents are there, and what is the expense deadline?",
        {"get_department_document_count", "search_documents"},
        ("3", "15"),
    ),
    (
        "What is the pet insurance policy?",
        {"search_documents"},
        ("enough information",),
    ),
    (
        "Which department has the most support tickets per 10 employees?",
        {"get_business_data"},
        ("hr",),
    ),
    (
        "What was the revenue growth percentage in May 2026?",
        {"get_business_data"},
        ("7.3",),
    ),
    (
        "How many open IT tickets were created in March 2026?",
        {"query_tickets"},
        ("4",),
    ),
    (
        "What is the average resolution time for high priority Finance tickets?",
        {"query_tickets"},
        ("5.4",),
    ),
    ("How many support tickets came in by phone?", {"query_tickets"}, ("43",)),
    (
        "Which department should handle this ticket: 'I was charged twice for my "
        "order'?",
        {"classify_ticket"},
        ("finance",),
    ),
]


def evaluate_rag(index: Retriever) -> int:
    passed = 0
    for question, expected, facts in RAG_CASES:
        result, hits = answer(index, question)
        relevant = {expected} if isinstance(expected, int) else expected
        if expected is None:
            ok = not result.sufficient and not result.source_ids
        else:
            ok = (
                result.sufficient
                and relevant & set(result.source_ids)  # any document that answers it
                and any(fact in result.answer.lower() for fact in facts)
            )
        passed += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {question} -> {result.answer}")
    return passed


def evaluate_agent(client: OllamaClient, index: Retriever, documents) -> int:
    tools = build_tools(index, documents, embed=client.embed)
    passed = 0
    for question, required_tools, facts in AGENT_CASES:
        result = run_agent(client, tools, question)
        used = {step.tool for step in result.steps if not step.error}
        text = result.answer.lower()
        ok = required_tools <= used and all(fact in text for fact in facts)
        passed += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {question} -> tools={sorted(used)}")
        print(f"         {result.answer}")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate EDI RAG and agent")
    parser.add_argument("--backend", choices=["pgvector", "memory"], default="pgvector")
    args = parser.parse_args()
    started = time.perf_counter()
    documents, chunks = load_corpus()
    try:
        with (
            OllamaClient() as client,
            open_index(client, chunks, args.backend) as index,
        ):
            print(f"RAG evaluation ({args.backend})")
            rag = evaluate_rag(index)
            print("Agent evaluation")
            agent = evaluate_agent(client, index, documents)
    except RuntimeError as error:
        print(f"error: {error}")
        return 1
    total = len(RAG_CASES) + len(AGENT_CASES)
    print(
        f"\nRAG {rag}/{len(RAG_CASES)} | Agent {agent}/{len(AGENT_CASES)} | "
        f"{time.perf_counter() - started:.1f}s"
    )
    return 0 if rag + agent == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
