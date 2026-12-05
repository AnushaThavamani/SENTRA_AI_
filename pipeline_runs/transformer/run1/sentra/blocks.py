import torch
import torch.nn as nn
from attention import MultiHeadAttention
from layers import PositionwiseFeedForward

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super(EncoderBlock, self).__init__()
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        
        # ASSUMED (not in paper): LayerNorm placement - Pre-LN or Post-LN standard Transformer uses LayerNorm after residual or before (Post-LN is original paper). Here we use Post-LN as in original Transformer.
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture (Encoder sub-layers: Self-Attention and FFN with residual connections and layer normalization). (source: page 3)
        # Sub-layer 1: Self-Attention
        attn_out = self.self_attn(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout1(attn_out))
        
        # Sub-layer 2: Position-wise Feed-Forward
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_out))
        
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super(DecoderBlock, self).__init__()
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture (Decoder sub-layers: Masked Self-Attention, Encoder-Decoder Cross-Attention, and FFN). (source: page 3)
        # Sub-layer 1: Masked Self-Attention
        attn_out1 = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(attn_out1))
        
        # Sub-layer 2: Encoder-Decoder Cross-Attention
        attn_out2 = self.cross_attn(query=x, key=encoder_output, value=encoder_output, mask=src_mask)
        x = self.norm2(x + self.dropout2(attn_out2))
        
        # Sub-layer 3: Position-wise Feed-Forward
        ff_out = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_out))
        
        return x