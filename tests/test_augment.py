from pathlib import Path

import pandas as pd

from enterprise_data_intelligence import classifier
from enterprise_data_intelligence.augment import Paraphrases, paraphrase
from enterprise_data_intelligence.classifier import (
    holdout_accuracy,
    load_jsonl,
    unseen_template_accuracy,
    with_paraphrases,
)
from enterprise_data_intelligence.synthetic import TEMPLATES

ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def structured(self, messages, schema, **options):
        assert schema is Paraphrases and "seed" in options
        return Paraphrases(paraphrases=self.texts)


def test_paraphrase_drops_blanks_duplicates_and_the_original() -> None:
    texts = ["My laptop is very slow", "PC is sluggish", "PC is sluggish ", " "]
    texts += [f"variant {i}" for i in range(6)]
    result = paraphrase(FakeClient(texts), "My laptop is very slow", seed=1)
    assert result == ["PC is sluggish"] + [f"variant {i}" for i in range(6)]


def tickets() -> pd.DataFrame:
    return pd.DataFrame(
        {"text": s, "department": d} for d, ss in TEMPLATES.items() for s in ss
    )


def paraphrases() -> pd.DataFrame:
    return pd.DataFrame(
        {"text": f"reworded {d} issue {i}", "department": d, "template": i}
        for d, ss in TEMPLATES.items()
        for i in range(len(ss))
    )


def test_with_paraphrases_tags_template_groups() -> None:
    data = with_paraphrases(tickets(), paraphrases())
    assert len(data) == 36 and data["paraphrase"].sum() == 18
    originals = data[~data["paraphrase"]]
    assert list(originals["template"][:6]) == [0, 1, 2, 3, 4, 5]


def test_held_out_template_paraphrases_never_reach_training(monkeypatch) -> None:
    data = with_paraphrases(tickets(), paraphrases())
    fitted_templates = []
    real_build = classifier.build_pipeline

    class Spy:
        def __init__(self) -> None:
            self.model = real_build()

        def fit(self, texts, labels):
            fitted_templates.append(set(data.loc[texts.index, "template"]))
            self.model.fit(texts, labels)
            return self

        def predict(self, texts):
            return self.model.predict(texts)

    monkeypatch.setattr(classifier, "build_pipeline", Spy)
    unseen_template_accuracy(data)
    assert len(fitted_templates) == 3
    held_out = [set(range(6)) - seen for seen in fitted_templates]
    assert all(len(h) == 2 for h in held_out)  # 3 folds x 2 unseen templates


def test_holdout_accuracy_reports_known_and_new_issues() -> None:
    test = pd.DataFrame(
        [
            {
                "text": "My refund has not arrived yet",
                "department": "Finance",
                "issue": "known",
            },
            {"text": "I need a password reset", "department": "IT", "issue": "new"},
        ]
    )
    scores = holdout_accuracy(tickets(), test)
    assert set(scores) == {"all", "known", "new"}
    assert scores["all"] == 1.0


def test_committed_data_files_are_well_formed() -> None:
    test = load_jsonl(ROOT / "data/eval/ticket_test.jsonl")
    assert len(test) == 36
    assert test.groupby(["department", "issue"]).size().eq(6).all()
    extra = load_jsonl(ROOT / "data/raw/ticket_paraphrases.jsonl")
    assert set(extra["department"]) == set(TEMPLATES)
    assert extra["template"].between(0, 5).all()
    assert not set(extra["text"].str.lower()) & set(test["text"].str.lower())
