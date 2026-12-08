"""Lesson 5 (condensed): async/await, gather, semaphore, logging, env config."""

import asyncio
import logging
import os
import time
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    max_concurrency: int
    log_level: str


def load_settings() -> Settings:
    return Settings(
        ollama_url=os.getenv("EDI_OLLAMA_URL", "http://localhost:11434"),
        max_concurrency=int(os.getenv("EDI_MAX_CONCURRENCY", "2")),
        log_level=os.getenv("EDI_LOG_LEVEL", "INFO"),
    )


logger = logging.getLogger("edi.lesson5")


async def fetch_document(doc_id: int, semaphore: asyncio.Semaphore) -> dict:
    async with semaphore:
        logger.info("start doc=%s", doc_id)
        await asyncio.sleep(1)  # stands in for network I/O; yields the event loop
        logger.info("done  doc=%s", doc_id)
        return {"id": doc_id, "title": f"Policy {doc_id}"}


async def run_concurrently(doc_ids: list[int], limit: int) -> list[dict]:
    semaphore = asyncio.Semaphore(limit)
    tasks = [fetch_document(doc_id, semaphore) for doc_id in doc_ids]
    return await asyncio.gather(*tasks)


async def ollama_version(base_url: str) -> str:
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
        response = await client.get("/api/version")
        response.raise_for_status()
        return response.json()["version"]


async def main() -> None:
    settings = load_settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.info("settings=%s", settings)

    doc_ids = [101, 102, 103, 104]
    started = time.perf_counter()
    results = await run_concurrently(doc_ids, settings.max_concurrency)
    elapsed = time.perf_counter() - started
    logger.info("fetched %d docs in %.2fs", len(results), elapsed)

    try:
        logger.info("ollama version=%s", await ollama_version(settings.ollama_url))
    except httpx.HTTPError as error:
        logger.warning("ollama unavailable: %s", error)


if __name__ == "__main__":
    asyncio.run(main())
