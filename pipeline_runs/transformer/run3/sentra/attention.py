import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
# SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
# SPEC: key_parameters = lrate = d_model^{-0.5} * min(step_num^{-0.5}, step_num * warmup_steps^{-1.5}) (source: page 7)
# SPEC: training_or_optimization_procedure = increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. (source: page 7)
# SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention as described in 'Attention Is All You Need'.
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        # ASSUMED (not in paper): dropout in attention for regularization - standard practice in Transformer implementations
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch_size, num_heads, seq_len_q, d_k)
            key: (batch_size, num_heads, seq_len_k, d_k)
            value: (batch_size, num_heads, seq_len_v, d_v)
            mask: (batch_size, 1, seq_len_q, seq_len_k) or broadcastable
        Returns:
            output: (batch_size, num_heads, seq_len_q, d_v)
            attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        d_k = query.size(-1)
        
        # Compute scaled dot-product: Q @ K^T / sqrt(d_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            # ASSUMED (not in paper): fill masked positions with a very large negative number (-1e9) for softmax
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module as described in 'Attention Is All You Need'.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        
        # Learned linear transformations for queries, keys, values, and output projection
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(self, q, k, v, mask=None):
        """
        Args:
            q: Queries of shape (batch_size, seq_len_q, d_model)
            k: Keys of shape (batch_size, seq_len_k, d_model)
            v: Values of shape (batch_size, seq_len_v, d_model)
            mask: Optional mask tensor
        Returns:
            output: Tensor of shape (batch_size, seq_len_q, d_model)
        """
        batch_size = q.size(0)
        
        # 1. Linear projections and reshape to split into multiple heads
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k) -> (batch_size, num_heads, seq_len, d_k)
        query = self.w_q(q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        key = self.w_k(k).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        value = self.w_v(v).view(batch_size, -1, self.num_heads, self.d_v).transpose(1, 2)
        
        if mask is not None:
            # If mask is 3D (batch_size, seq_len_q, seq_len_k), unsqueeze head dimension
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
                
        # 2. Apply scaled dot-product attention across all heads
        x, _ = self.attention(query, key, value, mask=mask)
        
        # 3. Concatenate heads and put through final linear layer
        # (batch_size, num_heads, seq_len_q, d_v) -> (batch_size, seq_len_q, num_heads * d_v) -> (batch_size, seq_len_q, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_v)
        
        return self.w_o(x)