import torch
import torch.nn as nn
import math

# SPEC: core_method_description = Figure 1: The Transformer - model architecture (source: page 3)

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism as described in "Attention Is All You Need".
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        # ASSUMED (not in paper): Dropout is applied to attention weights as standard practice in Transformer implementations.
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
        """
        d_k = query.size(-1)
        # Scale Q K^T by sqrt(d_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            # ASSUMED (not in paper): Masking out positions with a large negative value (-1e9) before softmax
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module that projects queries, keys, and values h times,
    performs scaled dot-product attention in parallel, and concatenates the results.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Projections for Q, K, V and the final output projection
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(dropout=dropout)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        batch_size = query.size(0)
        
        # 1. Linear projections and split into heads: (batch_size, seq_len, d_model) -> (batch_size, num_heads, seq_len, d_k)
        query = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        key = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        value = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 2. Apply scaled dot-product attention across all heads
        if mask is not None:
            # If mask is 2D or 3D, ensure it broadcasts across heads correctly
            if mask.dim() == 3:
                mask = mask.unsqueeze(1) # (batch_size, 1, seq_len, seq_len)
                
        x, _ = self.attention(query, key, value, mask=mask)
        
        # 3. Concatenate heads and put through final linear layer
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.w_o(x)