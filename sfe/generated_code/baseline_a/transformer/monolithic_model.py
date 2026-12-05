"""Baseline A: Monolithic Prompting (Ungrounded Transformer implementation)."""
import math
import torch
import torch.nn as nn

# UNGROUNDED GUESSES: No retrieval indexing or guardrail verification
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(self.dropout(attn), v)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=64, num_heads=2):  # Ungrounded head count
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
        out = out.transpose(1, 2).contiguous().view(B, S, self.d_model)
        return self.out(out)


class TransformerEncoder(nn.Module):
    def __init__(self, d_model=64, num_heads=2, num_layers=3, d_ff=128):  # Ungrounded hyperparameters
        super().__init__()
        self.d_model = d_model
        self.layers = nn.ModuleList([
            MultiHeadAttention(d_model, num_heads) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = self.norm(x + layer(x, x, x, mask))
        return x

if __name__ == "__main__":
    m = TransformerEncoder()
    x = torch.randn(2, 16, 64)
    print("Baseline A Output:", m(x).shape)
