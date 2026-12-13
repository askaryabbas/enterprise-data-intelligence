import pandas as pd
import pytest

from enterprise_data_intelligence.agent import build_tools, execute
from enterprise_data_intelligence.classifier import (
    classify,
    evaluate,
    load_model,
    train,
)
from enterprise_data_intelligence.synthetic import TEMPLATES


@pytest.fixture
def tickets() -> pd.DataFrame:
    rows = [
        {"text": prefix + sentence, "department": department}
        for department, sentences in TEMPLATES.items()
        for sentence in sentences
        for prefix in ["", "Hi, ", "Urgent: ", "Hello team, ", "Quick question: "]
    ]
    return pd.DataFrame(rows)


def test_random_split_overstates_accuracy_on_unseen_phrasing(tickets) -> None:
    results = evaluate(tickets)
    assert results["random_split_accuracy"] > results["unseen_template_accuracy"]
    assert results["unseen_confusion"].to_numpy().sum() == len(tickets)


def test_saved_model_round_trips_and_classifies(tickets, tmp_path) -> None:
    path = tmp_path / "model.joblib"
    train(tickets, path)
    result = classify(load_model(path), "My refund has not arrived yet")
    assert result["department"] == "Finance"
    assert 0 < result["confidence"] <= 1
    assert result["needs_review"] == (result["confidence"] < 0.6)


def test_classify_tool_validates_text_and_explains_missing_model(tickets, tmp_path):
    path = tmp_path / "model.joblib"
    tools = build_tools(index=None, documents=[], model_path=path)
    assert "edi-train" in execute(tools, "classify_ticket", {"text": "VPN"}).error

    train(tickets, path)
    step = execute(tools, "classify_ticket", {"text": "The VPN is not connecting"})
    assert step.output["department"] == "IT"
    assert execute(tools, "classify_ticket", {"text": ""}).error.startswith(
        "Invalid arguments"
    )
