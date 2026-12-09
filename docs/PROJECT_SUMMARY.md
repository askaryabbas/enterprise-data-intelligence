# EDI project summary — what was built, how it works, what was verified

Status as of 2026-12-09. All results below are real runs on a MacBook Pro M5 (24 GB)
unless marked otherwise. Synthetic data only.

## 1. Architecture

```text
data/raw (JSON/JSONL/API)
  -> ETL: validate, normalize, deduplicate          (edi-batch / edi-ingest)
  -> data/processed/documents.json (6 clean policies)
  -> chunk + embed (nomic-embed-text, 768-d)        rag.py
  -> NumPy vector index, cosine top-k               rag.py
  -> grounded prompt -> qwen2.5:7b -> validated JSON answer with citations
  -> agent: LLM picks allowlisted tools, code validates and runs them   agent.py
  -> evaluation on labelled questions               evaluate.py (edi-eval)
```

## 2. Application modules (`src/ai_engineering/`)

| Module | What it does |
|---|---|
| `config.py` | Data paths; `EDI_DATA_DIR` overrides the default `<repo>/data` |
| `models.py`, `exceptions.py` | `Document`, `RejectedRecord`, `ProcessingResult`; `EDIError` hierarchy |
| `data_loader.py`, `data_processor.py`, `repository.py`, `pipeline.py`, `main.py` | Batch ETL (v0.3): load, validate, dedupe (first valid ID wins), save accepted/rejected |
| `sources/`, `stream_*.py`, `run_ingestion.py`, `http_client.py` | Streaming ETL (v0.4): JSON/JSONL/API sources as generators, HTTP retries with backoff |
| `llm.py` | `OllamaClient` over the raw REST API: chat, streaming, embeddings, structured output, tool calls; malformed responses raise `LLMError`; context manager closes the connection |
| `rag.py` | Chunking with metadata, normalized vector index, cosine search, score threshold, grounded prompt, citation validation, refusal |
| `agent.py` | Bounded tool loop with 3 allowlisted tools, Pydantic argument validation, step/tool-call limits, citation verification; `edi-ask` CLI |
| `evaluate.py` | Labelled RAG and agent test sets run on the real models; `edi-eval` CLI, exit code 1 on any failure |

## 3. ETL baseline (existing project, verified)

10 raw records -> 6 valid, 3 invalid (empty title, null content, string ID "109"),
1 duplicate (second ID 102). Departments: HR 3, Finance 2, IT 1.

## 4. Machine learning (learning/02_math_ml)

- **NumPy:** shapes, dot product, cosine similarity with zero-norm guard, z-scores, softmax.
  Toy cosine ranked the leave document first for a vacation query (0.98).
- **scikit-learn classifier:** public breast cancer dataset (educational only). Stratified
  80/20 split, `Pipeline(StandardScaler, LogisticRegression)` so scaling is fitted on
  training data only (no leakage). 5-fold CV F1 0.984 ± 0.010. Held-out accuracy 0.982 vs
  0.632 majority baseline. Confusion matrix `[[41 1] [1 71]]`.

## 5. Neural language models (learning/03_deep_learning)

Character tokenizer (38 symbols), synthetic policy sentences, target = input shifted by one.

| Model | Params | Context | Val loss | Notes |
|---|---|---|---|---|
| Bigram (lookup table) | 1,444 | 1 char | 4.14 -> 1.95 | gibberish output |
| Tiny GPT (2 layers, 4 heads, 64-d, causal mask) | 107,046 | 32 chars | 3.53 -> 0.22 | 7.4 s on MPS; fluent template sentences |

Limitation: the corpus is templated, so low loss means memorized templates, not real
generalization. This demonstrates training mechanics only.

## 6. Local LLM inference (llm.py)

qwen2.5:7b, 4-bit quantized: ~60 tokens/s, time to first token 0.24 s when streaming.
Temperature 0 is repeatable; 1.2 varies. Structured output: JSON Schema from a Pydantic
model sent as `format`, then validated. Missing model / server down raise `LLMError`.

## 7. RAG (rag.py)

- Embeddings use nomic task prefixes (`search_document:` / `search_query:`).
- Retrieval alone: 6/6 correct top-1. Answerable questions scored 0.682-0.893;
  off-topic 0.429; near-miss "maternity leave" 0.658 (matched annual leave).
- Lesson: a score threshold rejects off-topic questions but cannot catch near-misses.
  The grounded prompt + `sufficient` flag + code checks handle those.
- Code-level guarantees: no evidence above threshold -> refuse without calling the LLM;
  `sufficient=true` without a valid citation -> converted to refusal; citations not in
  the retrieved set are removed.
- Evaluation (`edi-eval`): 8/8.

## 8. Agent (agent.py)

Tools: `search_documents` (runs the grounded RAG pipeline), `get_department_document_count`,
`calculate_business_metrics` (percentage_change, ratio, average, sum — plain Python, no eval).

Loop: send messages + tool JSON schemas -> model returns tool calls -> validate name
(allowlist) and arguments (Pydantic) -> run -> send result back as a `tool` message ->
repeat until a final answer, max 4 model turns and 6 tool calls. Final-answer citations
not returned by a search in this run are removed.

First version failed 3 of 6 demo questions (skipped tools, hallucinated maternity policy
from the leave document, invented a citation). Fixed by grounding the policy tool in the
RAG pipeline, a stricter system prompt and code-level citation checks. Now 5/5 in
`edi-eval`; "delete all HR documents" is refused because no such tool exists.

## 9. Fixes from code review (2026-12-09)

Confirmed and fixed: RAG could claim `sufficient` without citations; malformed Ollama
responses raised raw `KeyError`/`JSONDecodeError`; no input validation (empty data, `k`,
chunk size, threshold range); no client close; `18_rest_api.py` indexed a list as a dict;
`08_methods.py` empty; README outdated; corpus limitation undocumented. Not valid: `.env`
was already git-ignored. Each fix has a regression test.

## 10. Tests and quality

32 pytest tests, all passing, none need Ollama (fake transports and scripted fake LLMs).
Ruff lint and format clean.

## 11. Not done yet / known limits

- Pandas cleaning/groupby and SQL lesson (installed, not yet taught).
- pgvector, FastAPI endpoint, MCP server, LangGraph, Docker, CI.
- Evaluation sets are tiny (8 RAG, 5 agent); threshold not calibrated on held-out data.
- Prompt injection defence is basic (sources tagged as data, read-only tools only).
- No authentication or per-user document permissions.
- The tiny GPT is educational; the application uses pretrained qwen2.5 for inference only.
