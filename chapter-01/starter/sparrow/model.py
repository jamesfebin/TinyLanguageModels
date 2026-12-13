"""The Targeting Computer: a 1-layer transformer, about 0.2M parameters.

Input: three tokens, [position, speed, fire]. Output: a score for each of the 31
cells, read at the "fire" symbol. The highest score is where we fire.

It is written out by hand (no nn.TransformerEncoder) so later chapters can
open it up: the embeddings, the attention pattern and the MLP are all plain
attributes.
"""

import math

import torch
from torch import nn

CELLS = 31  # cells on the Ring, one score each


class Attention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.query_key_value = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.pattern = None  # the last attention pattern, kept for inspection

    def forward(self, x):  # x: (batch, seq, d_model)
        batch, seq, d_model = x.shape
        d_head = d_model // self.n_heads
        q, k, v = self.query_key_value(x).split(d_model, dim=-1)
        # (batch, seq, d_model) -> (batch, heads, seq, d_head)
        q, k, v = (t.view(batch, seq, self.n_heads, d_head).transpose(1, 2) for t in (q, k, v))

        scores = q @ k.transpose(-2, -1) / math.sqrt(d_head)
        future = torch.ones(seq, seq, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))  # a token can't look ahead
        self.pattern = scores.softmax(dim=-1)

        mixed = (self.pattern @ v).transpose(1, 2).reshape(batch, seq, d_model)
        return self.out(mixed)


class TargetingComputer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, d_mlp=512, seq_len=3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(seq_len, d_model)
        self.attention = Attention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_mlp), nn.ReLU(), nn.Linear(d_mlp, d_model))
        self.unembed = nn.Linear(d_model, CELLS, bias=False)
        # PyTorch starts embeddings with std 1, so each symbol's vector has length
        # about 11. Start them small (length about 1) like the other weights.
        for table in (self.embed, self.position):
            nn.init.normal_(table.weight, std=d_model ** -0.5)

    def forward(self, tokens):  # tokens: (batch, 3)
        slots = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embed(tokens) + self.position(slots)
        x = x + self.attention(x)
        x = x + self.mlp(x)
        return self.unembed(x[:, -1])  # scores for each cell, read at "fire"


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
