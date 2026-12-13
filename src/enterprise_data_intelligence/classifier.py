"""Support-ticket department classifier: TF-IDF + logistic regression."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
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
from enterprise_data_intelligence.llm import DEFAULT_EMBED_MODEL, OllamaClient
from enterprise_data_intelligence.synthetic import TEMPLATES

MODEL_PATH = PROCESSED_DIR / "models" / "ticket_classifier.joblib"
TEST_PATH = DATA_DIR / "eval" / "ticket_test.jsonl"
REVIEW_THRESHOLD = 0.6
PREFIX = "classification: "  # nomic-embed-text task prefix for classification
Embed = Callable[[list[str]], np.ndarray]  # texts -> (len(texts), dim) matrix
EMBED_BATCH = 64  # texts per Ollama request; one huge request can crash the runner


def build_pipeline() -> Pipeline:
    """TF-IDF baseline: offline, but only knows words seen in training."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


class CachedEmbedder:
    """Embeds each distinct text once; CV folds reuse the cached vectors."""

    def __init__(self, embed: Embed, prefix: str = PREFIX) -> None:
        self.embed, self.prefix = embed, prefix
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for start in range(0, len(missing), EMBED_BATCH):
            batch = missing[start : start + EMBED_BATCH]
            vectors = self.embed([self.prefix + t for t in batch])
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)  # unit length
            self.cache.update(zip(batch, vectors))
        return np.stack([self.cache[t] for t in texts])  # (len(texts), dim)


class EmbeddingVectorizer(BaseEstimator, TransformerMixin):
    """scikit-learn step: list of texts -> matrix of embeddings. Nothing to fit:
    the embedding model was pretrained, only the classifier on top is trained."""

    def __init__(self, embedder: CachedEmbedder) -> None:
        self.embedder = embedder

    def fit(self, texts, labels=None) -> "EmbeddingVectorizer":
        return self

    def transform(self, texts) -> np.ndarray:
        return self.embedder(list(texts))


def embedding_pipeline(
    embedder: CachedEmbedder, model: LogisticRegression | None = None
) -> Callable[[], Pipeline]:
    """Factory for the shipped model: frozen embeddings + logistic regression."""
    return lambda: Pipeline(
        [
            ("embed", EmbeddingVectorizer(embedder)),
            ("model", model or LogisticRegression(max_iter=1000)),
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


def train(
    tickets: pd.DataFrame,
    embed: Callable[..., np.ndarray],
    path: Path = MODEL_PATH,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> Pipeline:
    """Fit on embeddings and save only the classifier plus how to embed: the
    embedding function holds an HTTP client and must not be pickled."""
    embedder = CachedEmbedder(partial(embed, model=embed_model))
    pipeline = embedding_pipeline(embedder)()
    pipeline.fit(tickets["text"], tickets["department"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": pipeline.named_steps["model"],
            "embed_model": embed_model,
            "prefix": PREFIX,
            "sklearn_version": sklearn.__version__,
            "n_samples": len(tickets),
        },
        path,
    )
    return pipeline


def load_model(path: Path, embed: Callable[..., np.ndarray] | None) -> Pipeline:
    """Rebuild the pipeline with the caller's embedding function (OllamaClient.embed
    or a test fake), using the embedding model the classifier was trained on."""
    if not path.exists():
        raise ValueError("ticket classifier missing; run `uv run edi-train` first")
    if embed is None:
        raise ValueError("ticket classifier needs the embedding model, none given")
    bundle = joblib.load(path)  # joblib uses pickle: only load files you created
    if (
        bundle.get("sklearn_version") != sklearn.__version__
        or "classifier" not in bundle
    ):
        raise ValueError("classifier file is outdated; run `uv run edi-train`")
    embedder = CachedEmbedder(
        partial(embed, model=bundle["embed_model"]), bundle["prefix"]
    )
    return embedding_pipeline(embedder, bundle["classifier"])()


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
    print("shipped model: nomic-embed-text features (see edi-compare-features)")
    with OllamaClient() as client:
        train(with_paraphrases(tickets, paraphrases), client.embed)
        print(f"saved {MODEL_PATH.relative_to(PROCESSED_DIR.parent.parent)}")
        pipeline = load_model(MODEL_PATH, client.embed)
        for text in ["My refund still has not arrived", "VPN drops every hour"]:
            print(f"{text!r} -> {classify(pipeline, text)}")


if __name__ == "__main__":
    main()
