import logging

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from enterprise_data_intelligence.analytics import write_sqlite
from enterprise_data_intelligence.api import Services, create_app
from enterprise_data_intelligence.auth import User, hash_key, load_users
from enterprise_data_intelligence.classifier import train
from enterprise_data_intelligence.llm import ChatResult, LLMError
from enterprise_data_intelligence.models import Document
from enterprise_data_intelligence.rag import VectorIndex, chunk_documents
from enterprise_data_intelligence.ratelimit import RateLimiter

DOCS = [
    Document(101, "Leave Policy", "HR", "Employees receive 20 leave days."),
    Document(102, "Refund Policy", "Finance", "Refunds within 30 days."),
]
WORDS = ["leave", "refund", "vpn"]
ADMIN = {"X-API-Key": "admin-test-key"}
HR_ONLY = {"X-API-Key": "hr-test-key"}
USERS = {
    hash_key("admin-test-key"): User("admin", frozenset({"HR", "Finance", "IT"})),
    hash_key("hr-test-key"): User("hana", frozenset({"HR"})),
}


class FakeLLM:
    """Keyword embeddings and a canned chat reply: no Ollama needed."""

    def __init__(self, reply: str = "Employees get 20 leave days [101].") -> None:
        self.reply = reply

    def embed(self, texts: list[str], model: str | None = None) -> np.ndarray:
        return np.array([[text.lower().count(w) for w in WORDS] for text in texts])

    def chat(self, messages, **options) -> ChatResult:
        if self.reply == "fail":
            raise LLMError("Ollama not reachable")
        return ChatResult(self.reply, 0, 0, 0.0, [])


@pytest.fixture
def make_client(tmp_path):
    def build(
        llm: FakeLLM | None = None, limiter: RateLimiter | None = None
    ) -> TestClient:
        llm = llm or FakeLLM()
        index = VectorIndex(llm, chunk_documents(DOCS))
        services = Services(
            client=llm,
            index=index,
            documents=DOCS,
            users=USERS,
            db_path=tmp_path / "edi.db",
            model_path=tmp_path / "model.joblib",
            limiter=limiter or RateLimiter(per_minute=6000, burst=1000),
        )
        return TestClient(create_app(services), headers=ADMIN)

    return build


def test_health(make_client) -> None:
    with make_client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "retriever": "VectorIndex",
        "documents": 2,
    }


def test_search_ranks_documents_and_validates_input(make_client) -> None:
    with make_client() as client:
        hits = client.post("/search", json={"query": "refund rules", "k": 1}).json()
        assert hits == [
            {
                "doc_id": 102,
                "title": "Refund Policy",
                "department": "Finance",
                "location": "",
                "score": 1.0,
            }
        ]
        assert (
            client.post("/search", json={"query": "refund", "k": 50}).status_code == 422
        )
        assert client.post("/search", json={"k": 1}).status_code == 422


def test_ask_returns_verified_answer(make_client) -> None:
    with make_client() as client:
        body = client.post("/ask", json={"question": "How much leave?"}).json()
    # no tool ran, so citation [101] was never retrieved and is removed
    assert body == {
        "answer": "Employees get 20 leave days.",
        "stopped_reason": "final_answer",
        "steps": [],
    }


def test_llm_failure_becomes_502(make_client) -> None:
    with make_client(FakeLLM("fail")) as client:
        response = client.post("/ask", json={"question": "How much leave?"})
    assert response.status_code == 502
    assert "Ollama" in response.json()["detail"]


def test_classify_needs_trained_model(make_client, tmp_path) -> None:
    with make_client() as client:
        assert client.post("/classify", json={"text": "VPN broken"}).status_code == 503
        tickets = pd.DataFrame(
            {
                "text": [
                    "refund not received",
                    "my refund is late",
                    "vpn down",
                    "vpn slow",
                ],
                "department": ["Finance", "Finance", "IT", "IT"],
            }
        )
        train(
            tickets, client.app.state.services.client.embed, tmp_path / "model.joblib"
        )
        body = client.post("/classify", json={"text": "vpn keeps failing"}).json()
    assert body["department"] == "IT"
    assert set(body) == {"department", "confidence", "needs_review"}


def test_metrics_only_serves_named_reports(make_client, tmp_path) -> None:
    sales = pd.DataFrame(
        {
            "month": ["2026-01", "2026-02"],
            "region": ["N", "N"],
            "revenue": [100.0, 110.0],
        }
    )
    write_sqlite({"sales": sales}, tmp_path / "edi.db")
    with make_client() as client:
        rows = client.get("/metrics/monthly_revenue_growth").json()["rows"]
        assert rows[1]["growth_pct"] == 10.0
        assert client.get("/metrics/drop_table_sales").status_code == 422


def test_ticket_query_is_scoped_by_the_api_key(make_client, tmp_path) -> None:
    tickets = pd.DataFrame(
        {
            "created_at": ["2026-03-01", "2026-03-02"],
            "department": ["HR", "IT"],
            "status": ["open", "open"],
            "resolution_hours": [None, None],
        }
    )
    write_sqlite({"tickets": tickets}, tmp_path / "edi.db")
    with make_client() as client:
        everyone = client.post("/tickets/query", json={"status": "open"}).json()
        assert everyone["rows"][0]["tickets"] == 2
        hr = client.post("/tickets/query", json={"status": "open"}, headers=HR_ONLY)
        assert hr.json()["rows"][0]["tickets"] == 1 and hr.json()["scope"] == ["HR"]
        denied = client.post(
            "/tickets/query", json={"department": "IT"}, headers=HR_ONLY
        )
        assert denied.status_code == 403
        injected = client.post("/tickets/query", json={"status": "open' OR 1=1"})
        assert injected.status_code == 422


def test_rate_limit_is_per_key_and_returns_retry_after(make_client) -> None:
    limiter = RateLimiter(per_minute=6, burst=2, clock=lambda: 0.0)
    with make_client(limiter=limiter) as client:
        search = {"query": "leave"}
        assert [client.post("/search", json=search).status_code for _ in range(2)] == [
            200,
            200,
        ]
        limited = client.post("/search", json=search)
        assert limited.status_code == 429 and limited.headers["Retry-After"] == "10"
        assert client.post("/search", json=search, headers=HR_ONLY).status_code == 200
        assert client.get("/health").status_code == 200  # no key, not limited
        bad_key = client.post("/search", json=search, headers={"X-API-Key": "x"})
        assert bad_key.status_code == 401  # authentication is checked first


def test_protected_endpoints_need_a_valid_key(make_client) -> None:
    with make_client() as client:
        assert client.get("/health", headers={"X-API-Key": ""}).status_code == 200
        for headers in ({"X-API-Key": ""}, {"X-API-Key": "wrong"}):
            response = client.post("/search", json={"query": "refund"}, headers=headers)
            assert response.status_code == 401


def test_search_only_returns_departments_the_key_allows(make_client) -> None:
    with make_client() as client:
        hits = client.post("/search", json={"query": "refund", "k": 5}, headers=HR_ONLY)
    assert {hit["department"] for hit in hits.json()} == {"HR"}


def test_requests_are_logged_with_user_and_safe_request_id(make_client, caplog) -> None:
    caplog.set_level(logging.INFO, logger="edi.api")
    with make_client() as client:
        good = client.get("/metrics/x", headers={"X-Request-ID": "abc-123"})
        bad = client.post(
            "/search", json={"query": "leave"}, headers={"X-Request-ID": "a\nFAKE"}
        )
    assert good.headers["X-Request-ID"] == "abc-123"
    assert bad.headers["X-Request-ID"] != "a\nFAKE"  # replaced, not echoed into logs
    record = caplog.records[-1]
    assert (record.user, record.path, record.status) == ("admin", "/search", 200)


def test_api_keys_config_is_validated() -> None:
    entry = '{"%s": {"name": "x", "departments": ["Legal"]}}' % hash_key("k")
    with pytest.raises(ValueError, match="Legal"):
        load_users(entry)
    assert load_users("{}") == {}
