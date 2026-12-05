# --- model.py ---
import torch
import torch.nn as nn
from layers import TransformerEmbedding, PositionalEncoding
from blocks import EncoderBlock, DecoderBlock

class Encoder(nn.Module):
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout=dropout, max_len=max_len)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # Embed and add positional encoding
        x = self.embedding(x)
        x = self.positional_encoding(x)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.norm(x)

class Decoder(nn.Module):
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout=dropout, max_len=max_len)
        self.layers = nn.ModuleList([
            DecoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        # Embed and add positional encoding
        x = self.embedding(x)
        x = self.positional_encoding(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        return self.norm(x)

class Transformer(nn.Module):
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
    ):
        super().__init__()
        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len
        )
        # SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
        self.projection = nn.Linear(d_model, tgt_vocab_size)

        # ASSUMED (not in paper): Weight sharing between decoder embedding and projection layer - standard practice in Transformer implementations (e.g., Press & Wolf 2016) to improve performance and reduce parameter count.
        # Here we choose not to weight tie by default to stick strictly to independent parameters unless specified, but projection is separate as described.

    def encode(self, src, src_mask=None):
        return self.encoder(src, mask=src_mask)

    def decode(self, tgt, memory, src_mask=None, tgt_mask=None):
        return self.decoder(tgt, memory, src_mask=src_mask, tgt_mask=tgt_mask)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        memory = self.encode(src, src_mask=src_mask)
        out = self.decode(tgt, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        return self.projection(out)