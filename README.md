# AI Engineering — Enterprise Data Intelligence (EDI)

Learning workspace and EDI project: ingestion/ETL today; ML, local LLM, RAG and agent tooling in progress.

```bash
uv sync
uv run edi-ingest --source jsonl   # streaming ingestion (json | jsonl | api)
uv run edi-batch                   # batch pipeline
uv run pytest -q
```

Layout: `src/ai_engineering/` (package), `data/` (synthetic data), `learning/` (lessons), `tests/`.
