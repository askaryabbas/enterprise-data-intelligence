"""Step 1 of RAG: verify retrieval alone, before any LLM generation."""

from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.rag import (
    VectorIndex,
    chunk_documents,
    load_documents,
)

documents = load_documents()
chunks = chunk_documents(documents)
index = VectorIndex(OllamaClient(), chunks)
print(f"documents={len(documents)} chunks={len(chunks)} matrix={index.matrix.shape}")
print("first chunk:", chunks[0])

QUESTIONS = {
    "How many days do I have to request a refund?": 102,
    "How much annual leave do employees get?": 101,
    "Can I work from home?": 104,
    "What is the deadline for submitting expenses?": 107,
    "Do I need two-factor login?": 103,
    "What must new hires do?": 108,
    "What is the maternity leave policy?": None,  # absent from the corpus
    "What is the capital of France?": None,  # unrelated
}

for question, expected in QUESTIONS.items():
    hits = index.search(question, k=3)
    top = hits[0].chunk.doc_id
    verdict = "n/a" if expected is None else ("HIT" if top == expected else "MISS")
    ranked = ", ".join(f"{h.chunk.doc_id}:{h.score:.3f}" for h in hits)
    print(f"[{verdict:4}] {question:48} -> {ranked}")
