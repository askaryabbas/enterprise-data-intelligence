"""Compare TF-IDF and sentence-embedding features for the ticket classifier.

TF-IDF only matches words seen in training. A sentence embedding maps text to a
vector where similar meanings are close, so "vacation" lands near "annual leave"
even if "vacation" never appeared in a training ticket.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from enterprise_data_intelligence.analytics import clean_tickets, load_raw
from enterprise_data_intelligence.augment import PARAPHRASE_PATH
from enterprise_data_intelligence.classifier import (
    TEST_PATH,
    build_pipeline,
    holdout_accuracy,
    load_jsonl,
    unseen_template_accuracy,
    with_paraphrases,
)
from enterprise_data_intelligence.llm import OllamaClient

PREFIX = "classification: "  # nomic-embed-text task prefix for classification
Embed = Callable[[list[str]], np.ndarray]


class CachedEmbedder:
    """Embeds each distinct text once; CV folds reuse the cached vectors."""

    def __init__(self, embed: Embed, prefix: str = PREFIX) -> None:
        self.embed, self.prefix = embed, prefix
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            vectors = self.embed([self.prefix + t for t in missing])
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)  # unit length
            self.cache.update(zip(missing, vectors))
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


def embedding_pipeline(embedder: CachedEmbedder) -> Callable[[], Pipeline]:
    return lambda: Pipeline(
        [
            ("embed", EmbeddingVectorizer(embedder)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def compare_features(
    tickets: pd.DataFrame,
    paraphrases: pd.DataFrame,
    test: pd.DataFrame,
    embedder: CachedEmbedder,
) -> pd.DataFrame:
    augmented = with_paraphrases(tickets, paraphrases)
    datasets = {"templates": augmented[~augmented["paraphrase"]], "+ para": augmented}
    features = {"TF-IDF": build_pipeline, "embeddings": embedding_pipeline(embedder)}
    rows = {}
    for feature_name, make in features.items():
        for data_name, data in datasets.items():
            holdout = holdout_accuracy(data, test, make)
            rows[f"{feature_name}, {data_name}"] = {
                "unseen template (CV)": unseen_template_accuracy(data, make),
                **{f"hand-written {k}": v for k, v in holdout.items()},
            }
    return pd.DataFrame(rows).T


def main() -> None:
    tickets = clean_tickets(load_raw()["tickets"])
    paraphrases, test = load_jsonl(PARAPHRASE_PATH), load_jsonl(TEST_PATH)
    with OllamaClient() as client:
        embedder = CachedEmbedder(client.embed)
        table = compare_features(tickets, paraphrases, test, embedder)
    print(f"{len(embedder.cache)} distinct texts embedded")
    print(table.to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
