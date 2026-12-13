"""Support-ticket department classifier: TF-IDF + logistic regression."""

from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from enterprise_data_intelligence.analytics import clean_tickets, load_raw
from enterprise_data_intelligence.config import PROCESSED_DIR
from enterprise_data_intelligence.synthetic import TEMPLATES

MODEL_PATH = PROCESSED_DIR / "models" / "ticket_classifier.joblib"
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
    print(f"tickets: {len(tickets)}")
    print(tickets["department"].value_counts().to_string(), "\n")
    results = evaluate(tickets)
    print(f"random 5-fold accuracy:       {results['random_split_accuracy']:.3f}")
    print(f"unseen-template accuracy:     {results['unseen_template_accuracy']:.3f}")
    print("\nunseen-template report:\n" + results["unseen_report"])
    print("confusion matrix (rows = true, columns = predicted):")
    print(results["unseen_confusion"].to_string(), "\n")
    pipeline = train(tickets)
    print(f"saved {MODEL_PATH.relative_to(PROCESSED_DIR.parent.parent)}")
    for text in ["My refund still has not arrived", "VPN drops every hour"]:
        print(f"{text!r} -> {classify(pipeline, text)}")


if __name__ == "__main__":
    main()
