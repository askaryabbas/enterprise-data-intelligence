"""Step 2 of RAG: grounded generation, citations, refusal and a small evaluation."""

import time

from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.rag import (
    VectorIndex,
    answer,
    build_prompt,
    chunk_documents,
    load_documents,
)

index = VectorIndex(OllamaClient(), chunk_documents(load_documents()))

# (question, expected source id or None, acceptable facts: any one must appear)
EVAL_SET = [
    ("How many days do I have to request a refund?", 102, ("30",)),
    ("How much annual leave do employees get?", 101, ("20",)),
    ("How many days a week can I work remotely?", 104, ("two", "2")),
    ("What is the deadline for submitting expenses?", 107, ("15",)),
    ("Is multi-factor authentication required?", 103, ("mandatory", "required", "yes")),
    ("What is the maternity leave policy?", None, None),
    ("What is the capital of France?", None, None),
]

print("== The exact prompt sent for one question ==")
question = EVAL_SET[0][0]
for message in build_prompt(question, index.search(question, k=2)):
    print(f"[{message['role']}]\n{message['content']}\n")

print("== Evaluation ==")
passed = 0
for question, expected_id, facts in EVAL_SET:
    started = time.perf_counter()
    result, hits = answer(index, question)
    seconds = time.perf_counter() - started
    if expected_id is None:
        ok = not result.sufficient and not result.source_ids
    else:
        ok = (
            result.sufficient
            and expected_id in result.source_ids
            and any(f in result.answer.lower() for f in facts)
        )
    passed += ok
    print(
        f"[{'PASS' if ok else 'FAIL'}] {question}\n"
        f"       top={hits[0].chunk.doc_id}:{hits[0].score:.3f} "
        f"cited={result.source_ids} sufficient={result.sufficient} ({seconds:.1f}s)\n"
        f"       {result.answer}"
    )
print(f"\n{passed}/{len(EVAL_SET)} passed")
