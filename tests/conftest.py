import numpy as np
import pytest

KEYWORDS = [
    "refund",
    "invoice",
    "payment",
    "leave",
    "payslip",
    "vpn",
    "password",
    "mfa",
]


def keyword_embed(texts: list[str], model: str | None = None) -> np.ndarray:
    """Stand-in for OllamaClient.embed: one axis per keyword, plus a bias axis so no
    vector is all zeros. Same call signature, no Ollama needed."""
    rows = [[t.lower().count(w) for w in KEYWORDS] + [0.1] for t in texts]
    return np.array(rows, dtype=np.float32)


@pytest.fixture
def embed():
    return keyword_embed
