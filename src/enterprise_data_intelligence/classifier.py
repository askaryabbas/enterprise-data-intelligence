"""Support-ticket department classifier: TF-IDF + logistic regression."""

import json
from collections.abc import Callable
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from enterprise_data_intelligence.analytics import clean_tickets, load_raw
from enterprise_data_intelligence.augment import PARAPHRASE_PATH
from enterprise_data_intelligence.config import DATA_DIR, PROCESSED_DIR
from enterprise_data_intelligence.synthetic import TEMPLATES

MODEL_PATH = PROCESSED_DIR / "models" / "ticket_classifier.joblib"
TEST_PATH = DATA_DIR / "eval" / "ticket_test.jsonl"
REVIEW_THRESHOLD = 0.6


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def template_groups(texts: pd.Series) -> pd.Series:
    """Index of the base sentence each ticket was generated from (0-5)."""

    def find(text: str) -> int:
        for sentences in TEMPLATES.values():
            for position, sentence in enumerate(sentences):
                if sentence in text:
                    return position
        raise ValueError(f"no template matches: {text!r}")

    return texts.map(find)


def load_jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame(json.loads(line) for line in path.read_text().splitlines())


def with_paraphrases(tickets: pd.DataFrame, paraphrases: pd.DataFrame) -> pd.DataFrame:
    """Templated tickets plus LLM paraphrases, each tagged with its template group."""
    original = tickets[["text", "department"]].assign(
        template=template_groups(tickets["text"]), paraphrase=False
    )
    extra = paraphrases[["text", "department", "template"]].assign(paraphrase=True)
    return pd.concat([original, extra], ignore_index=True)


def unseen_template_accuracy(
    data: pd.DataFrame, make_pipeline: Callable[[], Pipeline] = build_pipeline
) -> float:
    """GroupKFold by template; train on every row of the training templates, score
    only the original tickets of the held-out templates (comparable to baseline).
    Paraphrases of a held-out template never reach training: that would leak it."""
    scores = []
    for train_idx, test_idx in GroupKFold(n_splits=3).split(
        data, groups=data["template"]
    ):
        train, test = data.iloc[train_idx], data.iloc[test_idx]
        test = test[~test["paraphrase"]]
        model = make_pipeline().fit(train["text"], train["department"])
        scores.append(accuracy_score(test["department"], model.predict(test["text"])))
    return float(sum(scores) / len(scores))


def holdout_accuracy(
    train: pd.DataFrame,
    test: pd.DataFrame,
    make_pipeline: Callable[[], Pipeline] = build_pipeline,
) -> dict[str, float]:
    """Accuracy on the hand-written test set, overall and per issue kind."""
    model = make_pipeline().fit(train["text"], train["department"])
    correct = model.predict(test["text"]) == test["department"]
    by_issue = correct.groupby(test["issue"]).mean()
    return {"all": float(correct.mean()), **{k: float(v) for k, v in by_issue.items()}}


def compare_augmentation(
    tickets: pd.DataFrame, paraphrases: pd.DataFrame, test: pd.DataFrame
) -> pd.DataFrame:
    """Before/after table: templates only vs templates + paraphrases."""
    augmented = with_paraphrases(tickets, paraphrases)
    baseline = augmented[~augmented["paraphrase"]]
    rows = {}
    for name, data in (("templates only", baseline), ("+ paraphrases", augmented)):
        rows[name] = {
            "train rows": len(data),
            "unseen template (CV)": unseen_template_accuracy(data),
            **{f"hand-written {k}": v for k, v in holdout_accuracy(data, test).items()},
        }
    return pd.DataFrame(rows).T.astype({"train rows": int})


def evaluate(tickets: pd.DataFrame) -> dict:
    texts, labels = tickets["text"], tickets["department"]
    groups = template_groups(texts)
    random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    unseen_cv = GroupKFold(n_splits=3)
    random_scores = cross_val_score(build_pipeline(), texts, labels, cv=random_cv)
    unseen_scores = cross_val_score(
        build_pipeline(), texts, labels, cv=unseen_cv, groups=groups
    )
    predicted = cross_val_predict(
        build_pipeline(), texts, labels, cv=unseen_cv, groups=groups
    )
    classes = sorted(labels.unique())
    return {
        "random_split_accuracy": float(random_scores.mean()),
        "unseen_template_accuracy": float(unseen_scores.mean()),
        "unseen_report": classification_report(labels, predicted, zero_division=0),
        "unseen_confusion": pd.DataFrame(
            confusion_matrix(labels, predicted, labels=classes),
            index=classes,
            columns=classes,
        ),
    }


def train(tickets: pd.DataFrame, path: Path = MODEL_PATH) -> Pipeline:
    pipeline = build_pipeline().fit(tickets["text"], tickets["department"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "sklearn_version": sklearn.__version__,
            "n_samples": len(tickets),
        },
        path,
    )
    return pipeline


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    if not path.exists():
        raise ValueError("ticket classifier missing; run `uv run edi-train` first")
    bundle = joblib.load(path)  # joblib uses pickle: only load files you created
    if bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("classifier was trained with another scikit-learn; retrain")
    return bundle["pipeline"]


def classify(pipeline: Pipeline, text: str) -> dict:
    probabilities = pipeline.predict_proba([text])[0]
    best = int(probabilities.argmax())
    confidence = round(float(probabilities[best]), 3)
    return {
        "department": str(pipeline.classes_[best]),
        "confidence": confidence,
        "needs_review": confidence < REVIEW_THRESHOLD,
    }


def main() -> None:
    tickets = clean_tickets(load_raw()["tickets"])
    paraphrases = load_jsonl(PARAPHRASE_PATH)
    test = load_jsonl(TEST_PATH)
    print(f"tickets: {len(tickets)}")
    print(tickets["department"].value_counts().to_string(), "\n")
    results = evaluate(tickets)
    print(f"random 5-fold accuracy:       {results['random_split_accuracy']:.3f}")
    print(f"unseen-template accuracy:     {results['unseen_template_accuracy']:.3f}")
    print("\nunseen-template report:\n" + results["unseen_report"])
    print("confusion matrix (rows = true, columns = predicted):")
    print(results["unseen_confusion"].to_string(), "\n")
    print(f"augmentation ({len(paraphrases)} LLM paraphrases, {len(test)} hand-written")
    print("test tickets: 18 reword known issues, 18 are new issues):")
    table = compare_augmentation(tickets, paraphrases, test)
    print(table.to_string(float_format="{:.3f}".format), "\n")
    pipeline = train(with_paraphrases(tickets, paraphrases))
    print(f"saved {MODEL_PATH.relative_to(PROCESSED_DIR.parent.parent)}")
    for text in ["My refund still has not arrived", "VPN drops every hour"]:
        print(f"{text!r} -> {classify(pipeline, text)}")


if __name__ == "__main__":
    main()
