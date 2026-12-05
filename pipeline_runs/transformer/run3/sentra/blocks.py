import torch
import torch.nn as nn
from attention import MultiHeadAttention
from layers import PositionwiseFeedForward

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)

class EncoderBlock(nn.Module):
    """
    Encoder block comprising self-attention and position-wise feed-forward layers
    with residual connections and layer normalization.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super(EncoderBlock, self).__init__()
        # ASSUMED (not in paper): Sub-layer structure following "Attention Is All You Need"
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention sub-layer with residual and norm (Pre-LN or Post-LN; paper uses Post-LN: x + Sublayer(LayerNorm(x)) or LayerNorm(x + Sublayer(x)))
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        # ASSUMED (not in paper): Post-layer normalization convention as commonly implemented
        attn_out = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_out))
        
        # Position-wise feed-forward sub-layer
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_out))
        
        return x


class DecoderBlock(nn.Module):
    """
    Decoder block comprising masked self-attention, encoder-decoder cross-attention,
    and position-wise feed-forward layers with residual connections and layer normalization.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super(DecoderBlock, self).__init__()
        # ASSUMED (not in paper): Sub-layer structure following Figure 1 of the paper
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        # 1. Masked self-attention
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        self_attn_out = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_out))
        
        # 2. Encoder-decoder cross-attention
        cross_attn_out = self.cross_attn(query=x, key=memory, value=memory, mask=src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_out))
        
        # 3. Position-wise feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_out))
        
        return x