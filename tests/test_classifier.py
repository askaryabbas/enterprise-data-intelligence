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


def test_saved_model_round_trips_and_classifies(tickets, tmp_path, embed) -> None:
    path = tmp_path / "model.joblib"
    train(tickets, embed, path)
    result = classify(load_model(path, embed), "My refund has not arrived yet")
    assert result["department"] == "Finance"
    assert 0 < result["confidence"] <= 1
    assert result["needs_review"] == (result["confidence"] < 0.6)


def test_classify_tool_validates_text_and_explains_missing_model(
    tickets, tmp_path, embed
):
    path = tmp_path / "model.joblib"
    tools = build_tools(index=None, documents=[], model_path=path, embed=embed)
    assert "edi-train" in execute(tools, "classify_ticket", {"text": "VPN"}).error

    train(tickets, embed, path)
    step = execute(tools, "classify_ticket", {"text": "The VPN is not connecting"})
    assert step.output["department"] == "IT"
    assert execute(tools, "classify_ticket", {"text": ""}).error.startswith(
        "Invalid arguments"
    )


def test_saved_file_holds_classifier_and_embed_config_not_the_client(
    tickets, tmp_path, embed
) -> None:
    import joblib

    path = tmp_path / "model.joblib"
    train(tickets, embed, path, embed_model="nomic-embed-text")
    bundle = joblib.load(path)
    assert set(bundle) == {
        "classifier",
        "embed_model",
        "prefix",
        "sklearn_version",
        "n_samples",
    }
    models_used = []

    def recording_embed(texts, model=None):
        models_used.append(model)
        return embed(texts)

    classify(load_model(path, recording_embed), "refund please")
    assert models_used == ["nomic-embed-text"]  # the model it was trained with


def test_load_model_refuses_old_files_and_missing_embedder(tmp_path, embed) -> None:
    import joblib
    import sklearn

    path = tmp_path / "old.joblib"
    joblib.dump({"pipeline": object(), "sklearn_version": sklearn.__version__}, path)
    with pytest.raises(ValueError, match="outdated"):
        load_model(path, embed)
    with pytest.raises(ValueError, match="needs the embedding model"):
        load_model(path, None)
