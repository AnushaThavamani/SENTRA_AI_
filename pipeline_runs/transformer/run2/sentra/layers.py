import math
import torch
import torch.nn as nn
from attention import MultiHeadAttention, ScaledDotProductAttention

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
# SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        # SPEC: core_method_description = Transformer positional encoding using sine and cosine functions of different frequencies (source: page 6, Section 3.5)
        self.dropout = nn.Dropout(p=dropout)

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
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # SPEC: core_method_description = Position-wise Feed-Forward Networks: FFN(x) = max(0, xW1 + b1)W2 + b2 (source: page 5, Section 3.3)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        # SPEC: core_method_description = In our specific models, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation... In the embedding layers, we multiply those weights by sqrt(d_model). (source: page 5, Section 3.4)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale embeddings by sqrt(d_model) as specified in Section 3.4
        return self.pos_encoding(self.embedding(x) * math.sqrt(self.d_model))