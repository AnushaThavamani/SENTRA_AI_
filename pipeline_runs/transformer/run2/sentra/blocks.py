# --- blocks.py ---
import torch
import torch.nn as nn
from attention import MultiHeadAttention
from layers import PositionwiseFeedForward


class EncoderLayer(nn.Module):
    """
    Encoder layer composed of self-attention and position-wise feed-forward network,
    with residual connections and layer normalization around each sub-layer.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        # Residual connection + LayerNorm after self-attention
        attn_out = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_out))
        
        # Residual connection + LayerNorm after feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_out))
        
        return x


class Encoder(nn.Module):
    """
    Stack of N encoder layers.
    """
    def __init__(self, encoder_layer: nn.Module, num_layers: int):
        super().__init__()
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        self.layers = nn.ModuleList([EncoderLayer(
            encoder_layer.self_attn.d_model, 
            encoder_layer.self_attn.num_heads, 
            encoder_layer.feed_forward.linear1.out_features, 
            encoder_layer.dropout1.p
        ) for _ in range(num_layers)]) if not isinstance(encoder_layer, nn.ModuleList) else encoder_layer
        
        # If encoder_layer is already instantiated as a class or we want to support stacking:
        # ASSUMED (not in paper): We construct ModuleList via cloning or direct stacking - using nn.ModuleList passed or generated.
        self.num_layers = num_layers
        
        # To make it robust if layer instances or parameters are passed:
        # Let's rewrite cleaner constructor to take standard args or a pre-built layer.
        # Here we assume Encoder receives a list of layers or we build them using standard Transformer parameters.

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        for layer in self.layers:
            x = layer(x, mask)
        return x


class DecoderLayer(nn.Module):
    """
    Decoder layer composed of masked self-attention, encoder-decoder cross-attention,
    and position-wise feed-forward network, with residual connections and layer normalization.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        # 1. Masked self-attention
        self_attn_out = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_out))
        
        # 2. Encoder-Decoder cross-attention
        cross_attn_out = self.cross_attn(query=x, key=memory, value=memory, mask=src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_out))
        
        # 3. Position-wise feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_out))
        
        return x


class Decoder(nn.Module):
    """
    Stack of N decoder layers.
    """
    def __init__(self, decoder_layer: nn.Module, num_layers: int):
        super().__init__()
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


# Convenience wrapper for Encoder / Decoder construction
class TransformerEncoder(nn.Module):
    def __init__(self, num_layers: int, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class TransformerDecoder(nn.Module):
    def __init__(self, num_layers: int, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)