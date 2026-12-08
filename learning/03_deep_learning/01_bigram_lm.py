"""Bigram next-token language model: tokens, logits, loss, gradients, generation."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from corpus import CharTokenizer, build_corpus, get_batch

torch.manual_seed(42)
gen = torch.Generator().manual_seed(42)

train_text, val_text = build_corpus()
tokenizer = CharTokenizer(train_text + val_text)
train_data, val_data = tokenizer.encode(train_text), tokenizer.encode(val_text)
print(
    f"vocab={tokenizer.vocab_size} train_tokens={len(train_data)} "
    f"val_tokens={len(val_data)}"
)
print("encode('Employees') ->", tokenizer.encode("Employees").tolist())

x, y = get_batch(train_data, block_size=8, batch_size=1, generator=gen)
print("input :", repr(tokenizer.decode(x[0].tolist())))
print("target:", repr(tokenizer.decode(y[0].tolist())), "(same text shifted by one)")


class BigramLM(nn.Module):
    """Each token directly looks up the logits for the next token."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.table(idx)  # (B, T) -> (B, T, V)
        if targets is None:
            return logits, None
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)  # last position only
            next_id = torch.multinomial(probs, num_samples=1)  # sample
            idx = torch.cat([idx, next_id], dim=1)
        return idx


@torch.no_grad()
def evaluate(model: nn.Module, data: torch.Tensor) -> float:
    model.eval()
    losses = [model(*get_batch(data, 8, 32, gen))[1].item() for _ in range(20)]
    model.train()
    return sum(losses) / len(losses)


model = BigramLM(tokenizer.vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
print(
    f"params={sum(p.numel() for p in model.parameters())} "
    f"| expected initial loss ~ ln(V) = {math.log(tokenizer.vocab_size):.3f}"
)

for step in range(1501):
    xb, yb = get_batch(train_data, block_size=8, batch_size=32, generator=gen)
    _, loss = model(xb, yb)  # forward pass
    optimizer.zero_grad()  # clear old gradients
    loss.backward()  # backprop: compute d(loss)/d(weight) for every weight
    optimizer.step()  # update weights using the gradients
    if step % 500 == 0:
        print(
            f"step {step:4d} train_loss={loss.item():.3f} "
            f"val_loss={evaluate(model, val_data):.3f}"
        )

start = tokenizer.encode("\n").unsqueeze(0)  # shape (1, 1)
print("--- generated ---")
print(tokenizer.decode(model.generate(start, 120)[0].tolist()))
