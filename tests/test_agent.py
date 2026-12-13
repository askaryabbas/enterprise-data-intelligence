import pandas as pd
import pytest

from enterprise_data_intelligence.agent import (
    MAX_STEPS,
    MetricArgs,
    Step,
    build_tools,
    calculate,
    execute,
    run_agent,
    verify_citations,
)
from enterprise_data_intelligence.analytics import write_sqlite
from enterprise_data_intelligence.llm import ChatResult
from enterprise_data_intelligence.models import Document

DOCS = [
    Document(101, "Leave", "HR", "Employees receive 20 paid leave days annually."),
    Document(107, "Expense", "Finance", "Expenses must be submitted within 15 days."),
]


def call(name: str, arguments) -> dict:
    return {"function": {"name": name, "arguments": arguments}}


class ScriptedClient:
    """Fake LLM that replays a fixed list of replies and records what it was sent."""

    def __init__(self, replies: list[ChatResult]):
        self.replies = replies
        self.sent: list[list[dict]] = []

    def chat(self, messages, **options) -> ChatResult:
        self.sent.append(list(messages))
        return self.replies[min(len(self.sent) - 1, len(self.replies) - 1)]


def reply(content: str = "", tool_calls=None) -> ChatResult:
    return ChatResult(content, 0, 0, 0.0, tool_calls or [])


@pytest.fixture
def tools():
    return build_tools(index=None, documents=DOCS)  # search tool unused here


def test_tool_result_is_fed_back_and_answer_returned(tools) -> None:
    client = ScriptedClient(
        [
            reply(
                tool_calls=[call("get_department_document_count", {"department": "HR"})]
            ),
            reply("There is 1 HR document."),
        ]
    )
    result = run_agent(client, tools, "How many HR documents?")
    assert result.answer == "There is 1 HR document."
    assert result.steps[0].output == {"department": "HR", "count": 1}
    tool_message = client.sent[1][-1]
    assert tool_message["role"] == "tool" and '"count": 1' in tool_message["content"]


def test_unknown_tool_and_invalid_args_become_errors_not_crashes(tools) -> None:
    client = ScriptedClient(
        [
            reply(
                tool_calls=[
                    call("delete_documents", {}),
                    call("get_department_document_count", {"department": "Legal"}),
                ]
            ),
            reply("I can't do that."),
        ]
    )
    result = run_agent(client, tools, "Delete Legal docs")
    assert "Unknown tool" in result.steps[0].error
    assert "Invalid arguments" in result.steps[1].error


def test_step_limit_stops_a_looping_model(tools) -> None:
    loop = reply(
        tool_calls=[
            call("calculate_business_metrics", {"metric": "sum", "values": [1, 2]})
        ]
    )
    result = run_agent(ScriptedClient([loop]), tools, "loop forever")
    assert result.stopped_reason == "step_limit" and len(result.steps) == MAX_STEPS


@pytest.mark.parametrize(
    ("metric", "values", "expected"),
    [
        ("percentage_change", [1200, 1500], 25.0),
        ("ratio", [3, 4], 0.75),
        ("average", [2, 4], 3.0),
        ("sum", [1, 2, 3], 6.0),
    ],
)
def test_calculate(metric, values, expected) -> None:
    assert calculate(MetricArgs(metric=metric, values=values))["result"] == expected


def test_calculate_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        calculate(MetricArgs(metric="percentage_change", values=[0, 5]))


def test_citations_not_returned_by_search_are_removed() -> None:
    steps = [Step("search_documents", {}, {"source_ids": [107], "sufficient": True})]
    assert verify_citations("Deadline is 15 days [107] [101].", steps) == (
        "Deadline is 15 days [107]."
    )


def test_business_data_tool_reads_named_report(tmp_path) -> None:
    db_path = tmp_path / "edi.db"
    sales = pd.DataFrame(
        {
            "month": ["2026-01", "2026-02"],
            "region": ["N", "N"],
            "revenue": [100.0, 125.0],
        }
    )
    write_sqlite({"sales": sales}, db_path)
    tools = build_tools(index=None, documents=DOCS, db_path=db_path)

    step = execute(tools, "get_business_data", {"report": "monthly_revenue_growth"})
    assert step.error is None
    assert step.output["rows"][0]["growth_pct"] is None  # NaN became JSON-safe None
    assert step.output["rows"][1]["growth_pct"] == 25.0

    step = execute(tools, "get_business_data", {"report": "DROP TABLE sales"})
    assert step.error.startswith("Invalid arguments")


def test_business_data_tool_explains_missing_database(tmp_path) -> None:
    tools = build_tools(index=None, documents=DOCS, db_path=tmp_path / "missing.db")
    step = execute(tools, "get_business_data", {"report": "monthly_revenue_growth"})
    assert "edi-analytics" in step.error


def test_empty_source_label_is_removed_with_invented_citation() -> None:
    text = "Revenue grew 7.3% in May.\n\nSource ID: [999]"
    assert verify_citations(text, steps=[]) == "Revenue grew 7.3% in May."


def test_department_permissions_limit_agent_tools() -> None:
    tools = build_tools(index=None, documents=DOCS, departments=frozenset({"HR"}))
    assert execute(tools, "get_department_document_count", {"department": "HR"}).output
    denied = execute(tools, "get_department_document_count", {"department": "Finance"})
    assert "not authorized" in denied.error
