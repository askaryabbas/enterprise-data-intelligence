"""Tiny synthetic corpus and character tokenizer shared by the language-model lessons.

Limitation (deliberate, educational): every sentence is SUBJECT + RULE from two small
lists. Validation sentences are unseen combinations, but they reuse the same words and
templates, so a low validation loss mostly shows the model memorised the templates. It
demonstrates training mechanics, not real language generalisation; that needs a large,
diverse corpus with documents held out by source.
"""

import itertools
import random

import torch

SUBJECTS = ["Employees", "Managers", "Contractors", "New employees", "Customers"]
RULES = [
    "receive 20 paid leave days annually",
    "can request a refund within 30 days",
    "must use multi-factor authentication",
    "may work remotely two days per week",
    "must submit expenses within 15 days",
    "must complete orientation",
    "must report security incidents within 24 hours",
    "should store documents in the approved system",
]


def build_corpus(seed: int = 42) -> tuple[str, str]:
    sentences = [f"{s} {r}." for s, r in itertools.product(SUBJECTS, RULES)]
    random.Random(seed).shuffle(sentences)
    split = int(len(sentences) * 0.85)
    return "\n".join(sentences[:split]) + "\n", "\n".join(sentences[split:]) + "\n"


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor([self.stoi[ch] for ch in text], dtype=torch.long)

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(
        len(data) - block_size - 1, (batch_size,), generator=generator
    )
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])  # shifted by 1
    return x, y


def pick_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
