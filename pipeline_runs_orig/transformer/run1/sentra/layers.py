import torch
import torch.nn as nn
import math

# ASSUMED (not in paper): We import ScaledDotProductAttention and MultiHeadAttention from attention.py just in case, though layers.py specifically defines FFN, PositionalEncoding, and Embedding Scaling.
from attention import ScaledDotProductAttention, MultiHeadAttention

class PositionwiseFeedForward(nn.Module):
    """
    Implements the position-wise feed-forward network:
    FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super(PositionwiseFeedForward, self).__init__()
        # SPEC: core_method_description = Evidence found in attention.pdf, page 3: Figure 1: The Transformer - model architecture. (source: page 3)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class PositionalEncoding(nn.Module):
    """
    Implements the sinusoidal positional encoding from Vaswani et al.
    PE_(pos, 2i) = sin(pos / 10000^(2i / d_model))
    PE_(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        # SPEC: core_method_description = Evidence found in attention.pdf, page 3: Figure 1: The Transformer - model architecture. (source: page 3)
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix of shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register buffer so it is saved with state_dict but not treated as a parameter
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerEmbedding(nn.Module):
    """
    Combines token embeddings scaled by sqrt(d_model) and positional encodings.
    """
    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(TransformerEmbedding, self).__init__()
        # SPEC: core_method_description = Evidence found in attention.pdf, page 3: Figure 1: The Transformer - model architecture. (source: page 3)
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout, max_len=max_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale embeddings by the square root of d_model as specified in the paper
        return self.pos_encoding(self.embedding(x) * math.sqrt(self.d_model))