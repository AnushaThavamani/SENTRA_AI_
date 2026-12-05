# --- model.py ---
import torch
import torch.nn as nn
from blocks import EncoderBlock, DecoderBlock
from layers import TransformerEmbedding

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
# SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)

class Encoder(nn.Module):
    """
    Transformer Encoder stack composed of N EncoderBlocks and an input embedding layer.
    """
    def __init__(self, vocab_size: int, num_layers: int, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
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
            x = layer(x, mask=mask)
        return self.norm(x)


class Decoder(nn.Module):
    """
    Transformer Decoder stack composed of N DecoderBlocks and an output embedding layer.
    """
    def __init__(self, vocab_size: int, num_layers: int, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size=vocab_size, d_model=d_model, dropout=dropout, max_len=max_len)
        self.layers = nn.ModuleList([
            DecoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, encoder_output=encoder_output, src_mask=src_mask, tgt_mask=tgt_mask)
        return self.norm(x)


class Transformer(nn.Module):
    """
    Full Transformer model containing Encoder, Decoder, and output projection head.
    """
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        num_layers: int = 6,
        d_model: int = 512,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000
    ):
        super().__init__()
        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len
        )
        # SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
        self.projection = nn.Linear(d_model, tgt_vocab_size)

        # ASSUMED (not in paper): Weight tying between decoder input embedding and output projection as commonly done, 
        # but here we follow standard explicit linear layer unless specified; paper mentions sharing weight matrix between embeddings and pre-softmax linear transformation.
        # Let's tie weights between target embedding and projection as described in Section 3.4.
        self.projection.weight = self.decoder.embedding.embedding.weight

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        return self.encoder(src, mask=src_mask)

    def decode(self, tgt: torch.Tensor, encoder_output: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        return self.decoder(tgt, encoder_output=encoder_output, src_mask=src_mask, tgt_mask=tgt_mask)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        encoder_output = self.encode(src, src_mask=src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask=src_mask, tgt_mask=tgt_mask)
        output = self.projection(decoder_output)
        return output