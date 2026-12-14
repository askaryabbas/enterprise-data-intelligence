import pandas as pd
import pytest
from pydantic import ValidationError

from enterprise_data_intelligence.agent import build_tools, execute
from enterprise_data_intelligence.analytics import (
    NotAuthorized,
    TicketQuery,
    query_tickets,
    ticket_sql,
    write_sqlite,
)

TICKETS = pd.DataFrame(
    {
        "ticket_id": [1, 2, 3, 4, 5],
        "created_at": [
            "2026-03-02",
            "2026-03-20",
            "2026-04-01",
            "2026-03-05",
            "2026-05-09",
        ],
        "department": ["IT", "IT", "IT", "HR", "Finance"],
        "priority": ["high", "low", "high", "high", "medium"],
        "channel": ["email", "chat", "email", "phone", "email"],
        "status": ["open", "closed", "open", "closed", "closed"],
        "resolution_hours": [None, 4.0, None, 10.0, 6.0],
        "text": ["a", "b", "c", "d", "e"],
    }
)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "edi.db"
    write_sqlite({"tickets": TICKETS}, path)
    return path


def rows(query: TicketQuery, db, departments=None) -> list[dict]:
    return query_tickets(query, db, departments)["rows"]


def test_filters_and_month_range(db) -> None:
    query = TicketQuery(
        department="IT", status="open", start_month="2026-03", end_month="2026-03"
    )
    assert rows(query, db) == [{"tickets": 1, "avg_resolution_hours": None}]


def test_single_month_filter(db) -> None:
    assert rows(TicketQuery(department="IT", month="2026-03"), db)[0]["tickets"] == 2


def test_group_by_month_averages_closed_tickets(db) -> None:
    result = rows(TicketQuery(group_by="month"), db)
    assert result[0] == {"month": "2026-03", "tickets": 3, "avg_resolution_hours": 7.0}
    assert [r["month"] for r in result] == ["2026-03", "2026-04", "2026-05"]


@pytest.mark.parametrize(
    "bad",
    [
        {"department": "IT' OR 1=1 --"},
        {"status": "open; DROP TABLE tickets"},
        {"start_month": "2026-03' OR '1'='1"},
        {"start_month": "2026-13"},
        {"group_by": "text"},
        {"sql": "SELECT * FROM tickets"},  # unknown fields are rejected, not ignored
        {"start_month": "2026-05", "end_month": "2026-03"},
        {"month": "2026-03", "start_month": "2026-01"},
    ],
)
def test_invalid_or_injected_values_are_rejected(bad) -> None:
    with pytest.raises(ValidationError):
        TicketQuery(**bad)


def test_values_are_parameters_never_sql_text() -> None:
    sql, params = ticket_sql(TicketQuery(department="HR", start_month="2026-01"))
    assert "HR" not in sql and "2026-01" not in sql
    assert params == ["HR", "2026-01"] and sql.count("?") == 2


def test_scope_limits_unfiltered_queries_and_blocks_other_departments(db) -> None:
    hr = frozenset({"HR"})
    assert rows(TicketQuery(group_by="department"), db, hr) == [
        {"department": "HR", "tickets": 1, "avg_resolution_hours": 10.0}
    ]
    with pytest.raises(NotAuthorized):
        query_tickets(TicketQuery(department="IT"), db, hr)


def test_missing_database_is_a_clear_error(tmp_path) -> None:
    with pytest.raises(ValueError, match="edi-analytics"):
        query_tickets(TicketQuery(), tmp_path / "missing.db")


def test_agent_tool_uses_the_callers_scope_not_the_models(db) -> None:
    tools = build_tools(None, [], db_path=db, departments=frozenset({"HR"}))
    denied = execute(tools, "query_tickets", {"department": "IT"})
    assert "not authorized" in denied.error
    allowed = execute(tools, "query_tickets", {"status": "closed"})
    assert (
        allowed.output["scope"] == ["HR"] and allowed.output["rows"][0]["tickets"] == 1
    )
    junk = execute(tools, "query_tickets", {"sql": "DELETE FROM tickets"})
    assert junk.error.startswith("Invalid arguments")
