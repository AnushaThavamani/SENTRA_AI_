"""Baseline B: Unguarded RAG (Transformer implementation without guardrail verification)."""
import math
import torch
import torch.nn as nn

class ScaledDotProductAttention(nn.Module):
    def forward(self, q, k, v, mask=None):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        return torch.matmul(torch.softmax(scores, dim=-1), v)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=64, num_heads=4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention()

    def forward(self, q, k, v, mask=None):
        B, S, _ = q.shape
        qh = self.q(q).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        kh = self.k(k).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        vh = self.v(v).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        out = self.attn(qh, kh, vh, mask)
        return self.out(out.transpose(1, 2).contiguous().view(B, S, self.d_model))

class TransformerEncoder(nn.Module):
    def __init__(self, d_model=64, num_heads=4, num_layers=2, d_ff=256, dropout=0.1):
        super().__init__()
        # Inferred / retrieved parameters without guardrail provenance tags
        self.layers = nn.ModuleList([
            MultiHeadAttention(d_model, num_heads) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = self.norm(x + layer(x, x, x, mask))
        return x
