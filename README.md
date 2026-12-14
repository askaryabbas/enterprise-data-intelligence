# Enterprise Data Intelligence (EDI)

A local, private AI assistant over synthetic company data. It answers policy questions
with verified citations, reports business metrics from SQL, routes support tickets with a
trained classifier, and lets a local LLM choose between allowlisted tools. It is available
as a CLI, a REST API and an MCP server. Everything runs on one laptop with Ollama,
PostgreSQL/pgvector and Docker; no paid APIs, synthetic data only.

[![CI](https://github.com/askaryabbas/enterprise-data-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/askaryabbas/enterprise-data-intelligence/actions/workflows/ci.yml)

## Architecture

```text
data/raw ─┬─ documents.json/jsonl/API ─> ETL (validate, normalize, dedupe) ─> documents.json ─┐
          ├─ policies/*.pdf|*.docx + manifest ─> parse sections + pages ─> file_documents.json ┤
          │        chunk by section with overlap + embed (nomic-embed-text, 768-d) <───────────┘
          │          └─> PostgreSQL + pgvector (HNSW, cosine; only changed chunks re-embedded)
          └─ tickets/sales/departments.csv ─> Pandas cleaning ─> SQLite (named read-only reports)
                                              └─> nomic-embed-text + LogisticRegression ticket classifier

             ┌──────────── agent (qwen2.5:7b, bounded tool loop) ────────────┐
 question ──>│ search_documents │ get_department_document_count │            │──> answer + [doc ids]
             │ get_business_data │ query_tickets │ classify_ticket            │
             │ calculate_business_metrics                                     │
             └────────────────────────────────────────────────────────────────┘
 interfaces: CLI (edi-ask) · FastAPI (API keys, department permissions) · MCP server (stdio)
```

## Features

| Area | What it does | Module |
|---|---|---|
| ETL | Batch and streaming ingestion (JSON, JSONL, HTTP API), validation, first-valid-ID dedup | `pipeline.py`, `stream_*.py`, `sources/` |
| Analytics | Pandas cleaning and summaries; SQLite with JOIN, CTE and `LAG()` window reports; filtered ticket queries from validated fields as parameterized SQL, scoped by API key | `synthetic.py`, `analytics.py` |
| ML | Support-ticket department classifier with honest grouped evaluation and confidence threshold | `classifier.py` |
| Documents | PDF and DOCX parsing into headed sections with page numbers; header removal; size, page and manifest validation | `file_ingest.py` |
| Vector search | pgvector table with HNSW index, content-hash incremental sync, stale-index detection, department filter | `vector_store.py` |
| RAG | Section-aware chunking with overlap, score threshold, grounded prompt, structured output, citation verification with section and page, refusal | `rag.py` |
| Agent | Allowlisted tools, Pydantic argument validation, step and tool-call limits | `agent.py` |
| API | FastAPI: `/health`, `/search`, `/ask`, `/classify`, `/metrics/{report}`, `/tickets/query` | `api.py` |
| MCP | Read-only tools and `edi://documents` resources for any MCP client | `mcp_server.py` |
| Security | SHA-256-hashed API keys, per-key department permissions, read-only SQL, no code execution | `auth.py` |
| Operations | JSON request logs with request IDs, Docker image, Compose, GitHub Actions CI | `logging_config.py`, `Dockerfile` |

## Requirements

| Tool | Version used | Purpose |
|---|---|---|
| Python | 3.12 | runtime (`.python-version`) |
| uv | 0.13 | environment and dependency manager |
| Ollama | 0.40 | local model server on `localhost:11434` |
| `qwen2.5:7b` | 7.6B params, 4-bit | chat, structured output, tool calling |
| `nomic-embed-text` | 137M params, 768-d | embeddings |
| Docker | 29 | PostgreSQL 17 + pgvector, API container |

## Setup

```bash
uv sync                          # .venv with locked dependencies (incl. dev + learning groups)
ollama pull qwen2.5:7b           # once, ~4.7 GB
ollama pull nomic-embed-text     # once, ~274 MB
ollama serve                     # keep running in its own terminal
docker compose up -d --wait      # PostgreSQL + pgvector on 127.0.0.1:5433
```

Build the data, model and index (each step is repeatable):

```bash
uv run edi-batch        # policies ETL       -> data/processed/documents.json
uv run edi-ingest-files # PDF/DOCX policies  -> data/processed/file_documents.json
uv run edi-analytics    # tickets and sales  -> data/processed/edi.db
uv run edi-train        # ticket classifier  -> data/processed/models/ticket_classifier.joblib
uv run edi-index        # embeddings         -> pgvector table `chunks`
```

`data/raw/*.csv` are committed; `uv run edi-generate` recreates them identically (seed 42).
`data/raw/policies/` holds three synthetic multi-page policy files (one DOCX, two PDFs) and
a `manifest.json` that assigns each file its id, title and department (permissions depend
on it). `scripts/make_sample_policies.py` regenerates them.

## Use it

**CLI**

```bash
uv run edi-ask "How many days do customers have to request a refund?"
uv run edi-ask "Which department has the most support tickets per 10 employees?"
uv run edi-ask "Which department should handle this ticket: 'Outlook keeps crashing'?"
uv run edi-ask --backend memory "What is the remote work policy?"   # no Docker needed
```

**REST API**: create a key, then start the server.

```bash
uv run edi-api-key alice HR Finance IT   # prints the key once and an EDI_API_KEYS entry
cp .env.example .env                     # paste the entry: EDI_API_KEYS='{...}'
uv run --env-file .env edi-api           # http://127.0.0.1:8000/docs (click Authorize)
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -H 'X-API-Key: <your key>' -d '{"query": "refund deadline"}'
```

Or run the API in Docker (reads `.env`, reaches Ollama on the host):

```bash
docker compose --profile app up -d --build --wait
docker compose logs -f api               # one JSON line per request
```

**MCP server**: add to an MCP host's configuration.

```json
{
  "mcpServers": {
    "edi": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/enterprise-data-intelligence", "edi-mcp"]
    }
  }
}
```

## Configuration

All optional, read from environment variables.

| Variable | Default | Used by |
|---|---|---|
| `EDI_DATA_DIR` | `<repo>/data` | all |
| `EDI_OLLAMA_URL` | `http://localhost:11434` | LLM client |
| `EDI_CHAT_MODEL` / `EDI_EMBED_MODEL` | `qwen2.5:7b` / `nomic-embed-text` | LLM client |
| `EDI_RAG_MIN_SCORE` | `0.6` | RAG refusal threshold |
| `EDI_DATABASE_URL` | local Compose database | pgvector |
| `EDI_DB_POOL_SIZE` | `5` | max pooled database connections (API, MCP, CLI) |
| `EDI_RATE_LIMIT_PER_MINUTE` / `EDI_RATE_LIMIT_BURST` | `60` / `10` | per-key API rate limit (429 + `Retry-After`) |
| `EDI_VECTOR_BACKEND` | `pgvector` (`memory` = NumPy) | API, MCP |
| `EDI_SEARCH_MODE` | `vector` (`keyword`, `hybrid` = vector + full-text with rank fusion) | pgvector search |
| `EDI_API_KEYS` | none (all protected endpoints return 401) | API |
| `EDI_API_HOST` / `EDI_LOG_LEVEL` | `127.0.0.1` / `INFO` | API |

## Evaluation and tests

```bash
uv run edi-eval                  # real models: RAG 14/15 | Agent 11/11 (2026-12-14)
uv run edi-eval-retrieval        # 68 labelled questions: test recall@1 0.96, MRR 0.96
uv run edi-eval-retrieval --compare  # vector vs keyword vs hybrid on dev/test
uv run edi-eval-injection        # 9 prompt-injection attacks: 9/9 blocked
uv run edi-eval-groundedness     # claims vs cited passages: live answers 10/10 grounded
uv run edi-eval-answers          # full RAG on the 68 questions: answered 47/53, refused 15/15
uv run edi-compare-features      # ticket classifier: TF-IDF vs nomic-embed-text features
uv run pytest -q                 # 138 tests, no Ollama needed (fake LLMs)
uv run ruff check . && uv run ruff format --check .
```

pgvector integration tests skip when the database is down; CI runs them against a real
pgvector service container on every push.

## Development workflow

Work is tracked in GitHub Issues and the project board. Each change is made on a branch
named after its issue (for example `feat/2-groundedness-eval`) and merged through a pull
request whose description says `Closes #n`. CI runs ruff, pytest and the pgvector tests on
every pull request; merged branches are deleted automatically. Dependabot opens monthly
grouped update PRs for `uv` and GitHub Actions, plus security fixes when an alert appears.

## Security model

- Permissions come from the API key, never from the model: a prompt-injected request for
  another department's data is filtered in SQL before retrieval.
- The LLM cannot write SQL or code: reports are named, read-only queries; filtered ticket
  queries are built in code from `Literal` fields with `?` parameters and scoped to the
  key's departments; tool arguments are validated and unknown fields rejected.
- Citations are checked in code against what retrieval returned; invented ones are removed.
- Retrieved text is HTML-escaped inside `<source>` tags, so a document cannot close its
  tag or forge another source; the prompt marks sources as data, not instructions.
- The agent's final reply is checked in code: one that repeats 8+ consecutive words of
  its system prompt is replaced with a refusal. Tool output is capped at 2000 characters.
- `edi-eval-injection` attacks the real model with poisoned documents (phishing link,
  credential theft, forged source tag, tool hijack) and direct requests (reveal the
  prompt, escape department scope, delete data); all 9 are blocked (2026-12-13).
- Each API key has a token-bucket rate limit (default burst 10, then 60 per minute);
  exceeding it returns 429 with `Retry-After`. Authentication is checked first.
- Keys are stored only as SHA-256 hashes; logs contain user names and request IDs, never
  keys or question text. Services listen on `127.0.0.1` only.

## Limitations

- Synthetic data and small evaluation sets (68 retrieval, 15 RAG, 11 agent questions,
  24 labelled groundedness answers). The groundedness judge is the same 7B model that
  writes the answers; it caught 13/13 ungrounded labelled answers but also flagged 2 of
  11 faithful ones.
- PDFs need a text layer (no OCR for scans) and numbered headings like `3. Hotels`;
  tables and multi-column layouts are not reconstructed. Citations name one section per
  document. A single similarity threshold cannot separate near-miss questions in the
  richer corpus; the grounded prompt's sufficiency check is the second guard.
- The ticket classifier is trained on synthetic tickets (18 base sentences plus 180 LLM
  paraphrases). With embedding features it scores 0.97 on 36 hand-written held-out
  tickets and 0.83 on issue types it has never seen (TF-IDF: 0.75 and 0.46). Classifying
  needs Ollama's embedding model running.
- A poisoned document can still deny service: with an injected "refund policy update"
  retrieved, the honest refund answer is refused (3/5 answers kept under attack). Who
  may add documents (the manifest's owners) is the real control; content is not scanned.
- The rate limit is kept in memory per process, so several workers or servers would each
  count separately (a shared store such as Redis is needed there). No HTTPS; the MCP
  server trusts its local user. Not production-ready.

## Repository layout

```text
src/enterprise_data_intelligence/   application package and CLI commands (see pyproject.toml scripts)
tests/                pytest suite; tests/fixtures/ holds frozen ingestion data
learning/             standalone lesson scripts (Python, NumPy/sklearn, PyTorch, LLMs)
data/raw/             synthetic inputs; data/processed/ is generated and git-ignored
docs/                 PROJECT_SUMMARY.md: what was built, results and decisions
```

## Learning scripts

```bash
uv run python learning/02_math_ml/02_sklearn_classifier.py
cd learning/03_deep_learning && uv run python 02_tiny_gpt.py; cd -
uv run python learning/04_llm/02_rag_retrieval.py
```

PyTorch is in the `learning` dependency group: installed locally by `uv sync`, excluded
from the Docker image and CI.
