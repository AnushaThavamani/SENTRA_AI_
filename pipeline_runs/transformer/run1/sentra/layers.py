import math
import torch
import torch.nn as nn

# ASSUMED (not in paper): We import ScaledDotProductAttention and MultiHeadAttention from attention.py just in case, though layers.py specifically defines PositionwiseFeedForward, positional encoding, and embeddings per the instruction.
from attention import MultiHeadAttention, ScaledDotProductAttention


class PositionalEncoding(nn.Module):
    """
    Positional Encoding using sinusoidal functions as described in Attention is All You Need.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        # SPEC: core_method_description = Evidence found in Attention.pdf, page 3: Figure 1: The Transformer - model architecture. (source: page 3)
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix once in log space
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Networks (FFN) consisting of two linear transformations 
    with a ReLU activation in between.
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # SPEC: core_method_description = Evidence found in Attention.pdf, page 3: Figure 1: The Transformer - model architecture. (source: page 3)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # FFN(x) = max(0, xW1 + b1)W2 + b2
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class TransformerEmbedding(nn.Module):
    """
    Embedding layer scaled by the square root of the model dimension (sqrt(d_model)),
    combined with sinusoidal positional encoding.
    """
    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        # SPEC: core_method_description = Evidence found in Attention.pdf, page 3: Figure 1: The Transformer - model architecture. (source: page 3)
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model=d_model, dropout=dropout, max_len=max_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale embeddings by sqrt(d_model) as specified in Attention is All You Need (Section 3.4)
        # ASSUMED (not in paper): Scaling factor applied directly to token embeddings before adding positional encodings.
        embedded = self.embedding(x) * math.sqrt(self.d_model)
        return self.positional_encoding(embedded)