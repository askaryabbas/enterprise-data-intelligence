# AI Engineering — Enterprise Data Intelligence (EDI)

A local, private AI assistant over synthetic company data: an ETL pipeline cleans policy
documents, a RAG pipeline answers policy questions with citations, and a bounded agent
chooses between allowlisted tools (policy search, document counts, business arithmetic).
Everything runs on the laptop with Ollama; no paid APIs.

- `src/ai_engineering/` — the application (importable package, CLI commands)
- `learning/` — standalone lesson scripts only; not part of the application
- `tests/` — automated tests (no Ollama needed; LLM calls are faked)
- `data/raw/` — synthetic input; `data/processed/` is generated (git-ignored)
- `docs/PROJECT_SUMMARY.md` — what was built and why

## Requirements

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.12 | runtime (`.python-version`) |
| uv | 0.13 | environment and dependency manager |
| Ollama | 0.40 | local model server on `localhost:11434` |
| `qwen2.5:7b` (Q4_K_M) | 7.6B params | chat, structured output, tool calling |
| `nomic-embed-text` | 137M params, 768-d | embeddings |

Python packages (`pyproject.toml`): httpx, numpy, pandas, pydantic, scikit-learn, torch;
dev: pytest, ruff.

## Setup

```bash
uv sync                          # create .venv and install locked dependencies
ollama pull qwen2.5:7b           # once
ollama pull nomic-embed-text     # once
ollama serve                     # keep running in its own terminal
```

## Run the application

```bash
uv run edi-batch                          # batch ETL -> data/processed/documents.json
uv run edi-ingest --source jsonl          # streaming ETL (json | jsonl | api)
uv run edi-ask "What is the refund window?"   # agent: tools + grounded answer
uv run edi-eval                           # RAG + agent evaluation on real models
```

`edi-batch` must run once before `edi-ask` / `edi-eval` (they read the processed data).

Configuration (environment variables, all optional):
`EDI_DATA_DIR`, `EDI_OLLAMA_URL`, `EDI_CHAT_MODEL`, `EDI_EMBED_MODEL`, `EDI_RAG_MIN_SCORE`.

## Review and verify

```bash
uv run pytest -q                 # unit tests (32), no Ollama required
uv run ruff check .              # lint
uv run ruff format --check .     # formatting
git log --oneline                # history
```

## Learning scripts

```bash
uv run python learning/01_python/21_async_logging_config.py
uv run python learning/02_math_ml/01_numpy_vectors.py
uv run python learning/02_math_ml/02_sklearn_classifier.py
cd learning/03_deep_learning && uv run python 01_bigram_lm.py && uv run python 02_tiny_gpt.py; cd -
uv run python learning/04_llm/01_ollama_inference.py
uv run python learning/04_llm/02_rag_retrieval.py
uv run python learning/04_llm/03_rag_answer_eval.py
uv run python learning/04_llm/04_agent_demo.py
```
