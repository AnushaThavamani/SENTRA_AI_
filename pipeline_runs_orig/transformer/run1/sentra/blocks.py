import torch
import torch.nn as nn
from attention import MultiHeadAttention
from layers import PositionwiseFeedForward

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)

class EncoderBlock(nn.Module):
    """
    Encoder block comprising self-attention and position-wise feed-forward networks,
    with residual connections and layer normalization (Post-LN Transformer convention).
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # ASSUMED (not in paper): Sub-layer components structure - standard Transformer encoder layer structure
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # 1. Self-attention sub-layer with residual connection and layer normalization
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        attn_output = self.self_attn(query=x, key=x, value=x, mask=mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # 2. Position-wise feed-forward sub-layer with residual connection and layer normalization
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        
        return x


class DecoderBlock(nn.Module):
    """
    Decoder block comprising masked self-attention, encoder-decoder cross-attention,
    and position-wise feed-forward networks, with residual connections and layer normalization.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # ASSUMED (not in paper): Sub-layer components structure - standard Transformer decoder layer structure
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        # 1. Masked self-attention sub-layer
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        self_attn_output = self.self_attn(query=x, key=x, value=x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_output))
        
        # 2. Encoder-decoder cross-attention sub-layer
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        cross_attn_output = self.cross_attn(query=x, key=memory, value=memory, mask=src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # 3. Position-wise feed-forward sub-layer
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_output))
        
        return x