import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
# SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
# SPEC: key_parameters = We varied the learning rate over the course of training, according to the formula: lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) (source: page 7)
# SPEC: training_or_optimization_procedure = This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. (source: page 7)
# SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)

# ASSUMED (not in paper): Implementation follows standard PyTorch Module design for Multi-Head Attention as described in "Attention Is All You Need".
# DEFERRED: Optimizer and learning rate scheduler (Equation 3) - belongs in training/optimization script.
# DEFERRED: Full Transformer model architecture - belongs in transformer.py or model.py.

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism as described in 'Attention Is All You Need'.
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: Query tensor of shape (batch_size, num_heads, seq_len_q, d_k)
            key: Key tensor of shape (batch_size, num_heads, seq_len_k, d_k)
            value: Value tensor of shape (batch_size, num_heads, seq_len_v, d_v)
            mask: Optional tensor of shape (batch_size, 1, seq_len_q, seq_len_k) or broadcastable
        Returns:
            output: Attention output tensor
            attention_weights: Softmax attention weights
        """
        d_k = query.size(-1)
        # Scaled dot-product: (Q * K^T) / sqrt(d_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            # Fill positions with -1e9 where mask is 0 (or False)
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module projecting queries, keys, and values before 
    applying scaled dot-product attention across multiple heads.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        # Projections for Q, K, V and final output projection
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            query: Query tensor of shape (batch_size, seq_len_q, d_model)
            key: Key tensor of shape (batch_size, seq_len_k, d_model)
            value: Value tensor of shape (batch_size, seq_len_v, d_model)
            mask: Optional mask tensor
        Returns:
            output: Projected multi-head attention output of shape (batch_size, seq_len_q, d_model)
        """
        batch_size = query.size(0)

        # 1. Linear projections and reshape to split into num_heads
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k) -> (batch_size, num_heads, seq_len, d_k)
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_v).transpose(1, 2)

        # Handle mask broadcasting if necessary
        if mask is not None:
            # If mask is 3D (batch_size, seq_len_q, seq_len_k), unsqueeze head dimension
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)

        # 2. Apply scaled dot-product attention
        x, _ = self.attention(Q, K, V, mask=mask)

        # 3. Concatenate heads and put through final linear layer
        # (batch_size, num_heads, seq_len_q, d_v) -> (batch_size, seq_len_q, num_heads * d_v) -> (batch_size, seq_len_q, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        output = self.w_o(x)
        return output