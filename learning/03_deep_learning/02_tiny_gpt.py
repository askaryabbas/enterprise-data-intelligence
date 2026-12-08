"""Tiny causal transformer (GPT-style) trained on the same corpus as the bigram."""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from corpus import CharTokenizer, build_corpus, get_batch, pick_device

torch.manual_seed(42)
gen = torch.Generator().manual_seed(42)
device = pick_device()

BLOCK_SIZE = 32  # context window, in tokens
N_EMBD = 64  # width of each token vector
N_HEAD = 4
N_LAYER = 2

train_text, val_text = build_corpus()
tokenizer = CharTokenizer(train_text + val_text)
train_data, val_data = tokenizer.encode(train_text), tokenizer.encode(val_text)


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        mask = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)).bool()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        head_dim = C // N_HEAD
        q, k, v = self.qkv(x).split(C, dim=2)  # each (B, T, C)
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, N_HEAD, head_dim).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / head_dim**0.5  # (B, heads, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # no future
        weights = F.softmax(scores, dim=-1)
        out = weights @ v  # (B, heads, T, head_dim)
        return self.proj(out.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        self.attn = CausalSelfAttention()
        self.ffn = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(), nn.Linear(4 * N_EMBD, N_EMBD)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # tokens exchange information
        return x + self.ffn(self.ln2(x))  # each token processed independently


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, N_EMBD)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        positions = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)  # (B, T, C)
        logits = self.head(self.ln_f(self.blocks(x)))  # (B, T, V)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, temperature: float = 1.0):
        for _ in range(max_new):
            logits, _ = self(idx[:, -BLOCK_SIZE:])  # crop to the context window
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


@torch.no_grad()
def evaluate(model: nn.Module, data: torch.Tensor) -> float:
    model.eval()
    losses = []
    for _ in range(20):
        xb, yb = get_batch(data, BLOCK_SIZE, 32, gen)
        losses.append(model(xb.to(device), yb.to(device))[1].item())
    model.train()
    return sum(losses) / len(losses)


model = TinyGPT(tokenizer.vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
print(f"device={device} params={sum(p.numel() for p in model.parameters()):,}")

started = time.perf_counter()
for step in range(1501):
    xb, yb = get_batch(train_data, BLOCK_SIZE, 32, gen)
    _, loss = model(xb.to(device), yb.to(device))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(
            f"step {step:4d} train_loss={loss.item():.3f} "
            f"val_loss={evaluate(model, val_data):.3f}"
        )
print(f"training time: {time.perf_counter() - started:.1f}s")

prompt = tokenizer.encode("Contractors ").unsqueeze(0).to(device)
for temperature in (0.5, 1.0):
    text = tokenizer.decode(model.generate(prompt, 80, temperature)[0].tolist())
    print(f"--- temperature={temperature} ---\n{text}")
print("val sentences (never trained on):", val_text.splitlines()[:3])
