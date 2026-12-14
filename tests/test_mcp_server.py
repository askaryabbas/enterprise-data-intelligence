import asyncio

import numpy as np
import pandas as pd
import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError

from enterprise_data_intelligence.classifier import train
from enterprise_data_intelligence.mcp_server import build_server
from enterprise_data_intelligence.models import Document
from enterprise_data_intelligence.rag import VectorIndex, chunk_documents

DOCS = [
    Document(101, "Leave Policy", "HR", "Employees receive 20 leave days."),
    Document(102, "Refund Policy", "Finance", "Refunds within 30 days."),
]


class KeywordEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        words = ["leave", "refund"]
        return np.array([[t.lower().count(w) for w in words] for t in texts], float)


@pytest.fixture
def server(tmp_path, embed):
    index = VectorIndex(KeywordEmbedder(), chunk_documents(DOCS))
    return build_server(
        index,
        DOCS,
        db_path=tmp_path / "edi.db",
        model_path=tmp_path / "m.joblib",
        embed=embed,
    )


def run(server, action):
    """Connect an in-process MCP client, run one coroutine, return its result."""

    async def go():
        async with Client(server) as client:
            return await action(client)

    return asyncio.run(go())


def test_tools_are_listed_with_schemas_and_read_only_hints(server) -> None:
    tools = run(server, lambda c: c.list_tools()).tools
    assert {t.name for t in tools} == {
        "search_documents",
        "count_documents",
        "get_business_report",
        "query_support_tickets",
        "classify_ticket",
    }
    search = next(t for t in tools if t.name == "search_documents")
    assert search.input_schema["properties"]["k"]["maximum"] == 10
    assert all(t.annotations.read_only_hint for t in tools)


def test_search_returns_scored_passages(server) -> None:
    result = run(server, lambda c: c.call_tool("search_documents", {"query": "refund"}))
    hits = result.structured_content["result"]
    assert not result.is_error
    assert hits[0]["doc_id"] == 102 and hits[0]["score"] == 1.0


def test_invalid_arguments_are_rejected(server) -> None:
    bad = run(server, lambda c: c.call_tool("count_documents", {"department": "Legal"}))
    assert bad.is_error
    short = run(server, lambda c: c.call_tool("search_documents", {"query": "x"}))
    assert short.is_error


def test_classify_reports_missing_model_then_works(server, tmp_path, embed) -> None:
    call = lambda c: c.call_tool("classify_ticket", {"text": "refund missing"})  # noqa: E731
    assert "edi-train" in run(server, call).content[0].text
    tickets = pd.DataFrame(
        {
            "text": ["refund late", "refund wrong", "leave days", "leave request"],
            "department": ["Finance", "Finance", "HR", "HR"],
        }
    )
    train(tickets, embed, tmp_path / "m.joblib")
    result = run(server, call)
    assert result.structured_content["department"] == "Finance"
    tools = run(server, lambda c: c.list_tools()).tools
    schema = next(t for t in tools if t.name == "classify_ticket").output_schema
    assert set(schema["required"]) == {"department", "confidence", "needs_review"}


def test_documents_are_readable_as_resources(server) -> None:
    text = (
        run(server, lambda c: c.read_resource("edi://documents/101")).contents[0].text
    )
    assert text.startswith("Leave Policy (HR)")

    async def read_missing(client):
        with pytest.raises(MCPError, match="unknown document id 999"):
            await client.read_resource("edi://documents/999")

    run(server, read_missing)


def test_ticket_query_tool_validates_and_reports_missing_database(server) -> None:
    bad = run(
        server,
        lambda c: c.call_tool("query_support_tickets", {"query": {"status": "x"}}),
    )
    assert bad.is_error
    missing = run(
        server,
        lambda c: c.call_tool("query_support_tickets", {"query": {"status": "open"}}),
    )
    assert missing.is_error and "edi-analytics" in missing.content[0].text
