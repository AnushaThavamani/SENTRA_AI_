# --- model.py ---
import torch
import torch.nn as nn
from layers import TransformerEmbedding
from blocks import Encoder, Decoder

class Transformer(nn.Module):
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.src_embedding = TransformerEmbedding(
            vocab_size=src_vocab_size,
            d_model=d_model,
            max_len=max_len,
            dropout=dropout
        )
        
        self.tgt_embedding = TransformerEmbedding(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            max_len=max_len,
            dropout=dropout
        )
        
        from blocks import EncoderLayer, DecoderLayer
        
        encoder_layer = EncoderLayer(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
        self.encoder = Encoder(encoder_layer=encoder_layer, num_layers=num_encoder_layers)
        
        decoder_layer = DecoderLayer(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
        self.decoder = Decoder(decoder_layer=decoder_layer, num_layers=num_decoder_layers)
        
        # SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
        self.projection = nn.Linear(d_model, tgt_vocab_size)
        
        # ASSUMED (not in paper): Weight tying between decoder embedding and output projection - standard practice in Transformer implementations to improve performance and reduce parameters.
        self.projection.weight = self.tgt_embedding.embedding.weight

        self._init_parameters()

    def _init_parameters(self):
        # ASSUMED (not in paper): Xavier uniform / Glorot initialization for transformer parameters, standard for Attention is All You Need.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        return self.encoder(self.src_embedding(src), src_mask)

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        return self.decoder(self.tgt_embedding(tgt), memory, src_mask, tgt_mask)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.projection(out)