"""Compare TF-IDF and sentence-embedding features for the ticket classifier.

TF-IDF only matches words seen in training. A sentence embedding maps text to a
vector where similar meanings are close, so "vacation" lands near "annual leave"
even if "vacation" never appeared in a training ticket.
"""

import pandas as pd

from enterprise_data_intelligence.analytics import clean_tickets, load_raw
from enterprise_data_intelligence.augment import PARAPHRASE_PATH
from enterprise_data_intelligence.classifier import (
    TEST_PATH,
    CachedEmbedder,
    build_pipeline,
    embedding_pipeline,
    holdout_accuracy,
    load_jsonl,
    unseen_template_accuracy,
    with_paraphrases,
)
from enterprise_data_intelligence.llm import OllamaClient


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
