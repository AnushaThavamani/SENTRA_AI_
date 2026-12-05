import math
import torch
import torch.nn as nn

# Import MultiHeadAttention or other components if needed, though layers.py uses PositionwiseFeedForward, PositionalEncoding, and Embeddings.
from attention import MultiHeadAttention

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
class PositionwiseFeedForward(nn.Module):
    """
    Implements the position-wise feed-forward network in the Transformer.
    Formula: FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class PositionalEncoding(nn.Module):
    """
    Implements sinusoidal positional encoding.
    PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix of shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0) # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerEmbedding(nn.Module):
    """
    Embeddings with scaling by sqrt(d_model) as specified in the paper.
    """
    def __init__(self, vocab_size: int, d_model: int):
        super(TransformerEmbedding, self).__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        # SPEC: core_method_description = Figure 1: The Transformer - model architecture. Scaling embeddings by sqrt(d_model) (source: page 5, Section 3.4)
        return self.emb(x) * math.sqrt(self.d_model)