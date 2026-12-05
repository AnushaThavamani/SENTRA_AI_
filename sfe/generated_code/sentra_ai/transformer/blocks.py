"""Transformer Encoder Building Block."""
import torch
import torch.nn as nn
from attention import MultiHeadAttention
from layers import PositionwiseFeedForward

class EncoderBlock(nn.Module):
    """Single Transformer encoder sub-layer stack: MHA -> Add&Norm -> FFN -> Add&Norm."""
    def __init__(self, d_model: int = 64, num_heads: int = 4, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        # SPEC: heads = 8, d_model = 512, d_ff = 2048 (source: Attention_Is_All_You_Need.pdf, Page 5)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x
