"""Main Transformer Encoder Model Architecture."""
import torch
import torch.nn as nn
from layers import PositionalEncoding
from blocks import EncoderBlock

# SPEC: encoder layers = 6 (source: Attention_Is_All_You_Need.pdf, Page 3)
# SPEC: d_model = 512 (source: Attention_Is_All_You_Need.pdf, Page 3)
# SPEC: heads = 8 (source: Attention_Is_All_You_Need.pdf, Page 5)
# SPEC: d_ff = 2048 (source: Attention_Is_All_You_Need.pdf, Page 5)
# SPEC: dropout = 0.1 (source: Attention_Is_All_You_Need.pdf, Page 8)
class TransformerEncoder(nn.Module):
    """Full Stacked Transformer Encoder Architecture."""
    def __init__(self, d_model: int = 64, num_heads: int = 4, num_layers: int = 2, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        # SPEC: d_model = 512 (source: Attention_Is_All_You_Need.pdf, Page 3)
        # SPEC: encoder layers = 6 (source: Attention_Is_All_You_Need.pdf, Page 3)
        self.d_model = d_model
        self.num_layers = num_layers
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
