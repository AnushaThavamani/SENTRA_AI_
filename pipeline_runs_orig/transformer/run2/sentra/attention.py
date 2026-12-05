import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
# SPEC: core_equations_or_formal_rules = We also use the usual learned linear transfor- mation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
# SPEC: key_parameters = lrate = d_model^{-0.5} * min(step_num^{-0.5}, step_num * warmup_steps^{-1.5}) (source: page 7)
# SPEC: training_or_optimization_procedure = This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. (source: page 7)
# SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism as described in 'Attention Is All You Need'.
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        # ASSUMED (not in paper): Dropout is applied to attention weights as mentioned in section 3.2.1 (Regularization).
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: Queries of shape (..., seq_len_q, d_k)
            k: Keys of shape (..., seq_len_k, d_k)
            v: Values of shape (..., seq_len_k, d_v)
            mask: Optional mask tensor of shape broadcastable to (..., seq_len_q, seq_len_k)
        """
        d_k = q.size(-1)
        # Compute scaling factor 1 / sqrt(d_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            # ASSUMED (not in paper): Fill masked positions with a large negative value (-1e9) so softmax yields ~0.
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        output = torch.matmul(attention_weights, v)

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
        self.d_v = d_model // num_heads

        # Linear projections for queries, keys, and values
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Final output linear projection
        self.W_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _reshape_for_scores(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Reshape tensor from (batch_size, seq_len, d_model) to (batch_size, num_heads, seq_len, d_k)
        """
        seq_len = x.size(1)
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            q: Queries of shape (batch_size, seq_len_q, d_model)
            k: Keys of shape (batch_size, seq_len_k, d_model)
            v: Values of shape (batch_size, seq_len_k, d_model)
            mask: Optional mask of shape (batch_size, 1, seq_len_q, seq_len_k) or broadcastable
        """
        batch_size = q.size(0)

        # 1. Linear projections and reshape for multi-head attention
        # Shape: (batch_size, num_heads, seq_len, d_k)
        q = self._reshape_for_scores(self.W_q(q), batch_size)
        k = self._reshape_for_scores(self.W_k(k), batch_size)
        v = self._reshape_for_scores(self.W_v(v), batch_size)

        # If mask is provided for multi-head, expand/adapt if needed.
        # ASSUMED (not in paper): Handling standard causal or padding masks appropriately.
        if mask is not None and mask.dim() == 3:
            # Add head dimension if not present: (batch_size, seq_len_q, seq_len_k) -> (batch_size, 1, seq_len_q, seq_len_k)
            mask = mask.unsqueeze(1)

        # 2. Apply scaled dot-product attention across all heads
        x, _ = self.attention(q, k, v, mask=mask)

        # 3. Concatenate heads and put through final linear layer
        # Shape transition: (batch_size, num_heads, seq_len_q, d_v) -> (batch_size, seq_len_q, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        output = self.W_o(x)
        return output