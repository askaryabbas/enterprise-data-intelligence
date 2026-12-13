import numpy as np
import pandas as pd

from enterprise_data_intelligence.classifier import (
    PREFIX,
    CachedEmbedder,
    embedding_pipeline,
)
from enterprise_data_intelligence.embedding_classifier import compare_features
from enterprise_data_intelligence.synthetic import TEMPLATES

KEYWORDS = {
    "Finance": ("refund", "invoice", "money", "payment", "charged", "expense"),
    "HR": ("leave", "payslip", "orientation", "remote", "salary", "holiday"),
    "IT": ("mfa", "laptop", "vpn", "password", "outlook", "python"),
}


def fake_embed(texts: list[str]) -> np.ndarray:
    """3-d 'meaning' vector: one axis per department's keywords, plus noise."""
    rows = []
    for text in texts:
        lower = text.lower()
        rows.append([sum(w in lower for w in KEYWORDS[d]) + 0.1 for d in KEYWORDS])
    return np.array(rows, dtype=np.float32)


class CountingEmbed:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.calls.append(texts)
        return np.array([[3.0, 4.0] if t.endswith("a") else [0.0, 0.0] for t in texts])


def test_cached_embedder_prefixes_normalizes_and_embeds_each_text_once() -> None:
    embed = CountingEmbed()
    embedder = CachedEmbedder(embed)
    first = embedder(["a", "b", "a"])
    second = embedder(["a", "b"])
    assert embed.calls == [
        [PREFIX + "a", PREFIX + "b"]
    ]  # duplicates and repeats cached
    np.testing.assert_allclose(first[0], [0.6, 0.8])  # unit length
    np.testing.assert_allclose(first[1], [0.0, 0.0])  # zero vector stays zero, no NaN
    assert first.shape == (3, 2) and np.array_equal(first[:2], second)


def test_embedding_pipeline_trains_a_classifier_on_vectors() -> None:
    texts = [s for ss in TEMPLATES.values() for s in ss]
    labels = [d for d, ss in TEMPLATES.items() for _ in ss]
    model = embedding_pipeline(CachedEmbedder(fake_embed))().fit(texts, labels)
    assert list(model.predict(["Where is my refund", "VPN down again"])) == [
        "Finance",
        "IT",
    ]


def test_compare_features_reports_four_configurations() -> None:
    tickets = pd.DataFrame(
        {"text": s, "department": d} for d, ss in TEMPLATES.items() for s in ss
    )
    paraphrases = pd.DataFrame(
        {"text": f"{ss[i]} again", "department": d, "template": i}
        for d, ss in TEMPLATES.items()
        for i in range(len(ss))
    )
    test = pd.DataFrame(
        [
            {"text": "Refund please", "department": "Finance", "issue": "known"},
            {"text": "Holiday request", "department": "HR", "issue": "new"},
        ]
    )
    table = compare_features(tickets, paraphrases, test, CachedEmbedder(fake_embed))
    assert list(table.index) == [
        "TF-IDF, templates",
        "TF-IDF, + para",
        "embeddings, templates",
        "embeddings, + para",
    ]
    assert table.loc["embeddings, + para", "hand-written all"] == 1.0


def test_cached_embedder_sends_large_inputs_in_batches(monkeypatch) -> None:
    from enterprise_data_intelligence import classifier

    monkeypatch.setattr(classifier, "EMBED_BATCH", 2)
    embed = CountingEmbed()
    result = CachedEmbedder(embed)(["a", "b", "c", "d", "e"])
    assert [len(call) for call in embed.calls] == [2, 2, 1]
    assert result.shape == (5, 2)
