"""Positional Encodings and Feed-Forward Networks."""
import math
import torch
import torch.nn as nn

# SPEC: sinusoidal positional encoding (source: Attention_Is_All_You_Need.pdf, Page 6)
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding using sine and cosine functions of different frequencies."""
    def __init__(self, d_model: int = 64, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        # SPEC: d_model = 512 (source: Attention_Is_All_You_Need.pdf, Page 3)
        # SPEC: dropout = 0.1 (source: Attention_Is_All_You_Need.pdf, Page 8)
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# SPEC: d_ff = 2048 (source: Attention_Is_All_You_Need.pdf, Page 5)
class PositionwiseFeedForward(nn.Module):
    """Two linear transformations with a ReLU activation in between."""
    def __init__(self, d_model: int = 64, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        # SPEC: d_ff = 2048 (source: Attention_Is_All_You_Need.pdf, Page 5)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))
