"""Scaled Dot-Product and Multi-Head Attention mechanisms."""
import math
import torch
import torch.nn as nn

# SPEC: core_method_description = Scaled Dot-Product Attention (source: Attention_Is_All_You_Need.pdf, Page 4)
class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V"""
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        # SPEC: dropout = 0.1 (source: Attention_Is_All_You_Need.pdf, Page 8)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return torch.matmul(attn_weights, v), attn_weights


# SPEC: num_heads = 8, d_model = 512 (source: Attention_Is_All_You_Need.pdf, Page 5)
class MultiHeadAttention(nn.Module):
    """Multi-Head Attention module with parallel linear projections."""
    def __init__(self, d_model: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        # SPEC: d_model = 512 (source: Attention_Is_All_You_Need.pdf, Page 3)
        # SPEC: heads = 8 (source: Attention_Is_All_You_Need.pdf, Page 5)
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(self, query, key, value, mask=None):
        B, S, _ = query.shape
        q = self.q_proj(query).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        context, _ = self.attention(q, k, v, mask)
        context = context.transpose(1, 2).contiguous().view(B, S, self.d_model)
        return self.out_proj(context)
