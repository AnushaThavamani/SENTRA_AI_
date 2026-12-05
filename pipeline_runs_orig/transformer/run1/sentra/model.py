# --- model.py ---
import torch
import torch.nn as nn
from layers import TransformerEmbedding
from blocks import EncoderBlock, DecoderBlock

class Encoder(nn.Module):
    """
    Encoder stack consisting of N EncoderBlocks.
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    """
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size=vocab_size, d_model=d_model, dropout=dropout, max_len=max_len)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class Decoder(nn.Module):
    """
    Decoder stack consisting of N DecoderBlocks.
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    """
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size=vocab_size, d_model=d_model, dropout=dropout, max_len=max_len)
        self.layers = nn.ModuleList([
            DecoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)

class Transformer(nn.Module):
    """
    Full Transformer model combining Encoder, Decoder, and output projection layer.
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    # SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
    """
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 512, num_layers: int = 6, num_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.encoder = Encoder(vocab_size=src_vocab_size, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, dropout=dropout, max_len=max_len)
        self.decoder = Decoder(vocab_size=tgt_vocab_size, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, dropout=dropout, max_len=max_len)
        
        # SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
        self.projection = nn.Linear(d_model, tgt_vocab_size)
        
        # ASSUMED (not in paper): Weight sharing between decoder embedding and projection layer - standard practice in Transformer implementations (e.g., Press & Wolf, 2016) to improve performance and reduce parameters.
        # self.projection.weight = self.decoder.embedding.embedding.weight

        self._init_parameters()

    def _init_parameters(self):
        # ASSUMED (not in paper): Xavier uniform / Glorot initialization for transformer weights as standard practice.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        return self.encoder(src, src_mask)

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        return self.decoder(tgt, memory, src_mask, tgt_mask)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.projection(out)