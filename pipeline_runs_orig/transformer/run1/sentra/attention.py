import torch
import torch.nn as nn
import math

# SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
# SPEC: core_equations_or_formal_rules = We also use the usual learned linear transfor- mation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
# SPEC: key_parameters = We varied the learning rate over the course of training, according to the formula: lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. (source: page 7) - DEFERRED: Learning rate scheduler belongs in the training/optimizer script.
# SPEC: training_or_optimization_procedure = We varied the learning rate over the course of training, according to the formula: lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3)... (source: page 7) - DEFERRED: Training optimization procedure belongs in the training script.
# SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9) - DEFERRED: Dataset handling belongs in a data loading script.


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention as described in 'Attention Is All You Need', Section 3.2.1.
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        # ASSUMED (not in paper): Dropout is used as specified in Section 5.4 Regularization (dropout = 0.1)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
        
        Args:
            query: tensor of shape (batch_size, num_heads, seq_len_q, d_k)
            key: tensor of shape (batch_size, num_heads, seq_len_k, d_k)
            value: tensor of shape (batch_size, num_heads, seq_len_v, d_v)
            mask: optional tensor of shape (batch_size, 1, seq_len_q, seq_len_k) or broadcastable
            
        Returns:
            output: tensor of shape (batch_size, num_heads, seq_len_q, d_v)
            attention_weights: tensor of shape (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        d_k = query.size(-1)
        
        # Compute scaling factor: 1 / sqrt(d_k)
        # SPEC: Scaled dot-product attention scaling (source: page 4, Section 3.2.1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            # ASSUMED (not in paper): Setting masked positions to a very large negative value (-1e9) 
            # so that their softmax probability approaches zero.
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism as described in 'Attention Is All You Need', Section 3.2.2.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        
        # Projections for Q, K, V and final output projection W_o
        # SPEC: Multi-head attention projects queries, keys and values h times (source: page 4, Section 3.2.2)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(dropout=dropout)
        
    def _transpose_for_scores(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Reshape and transpose tensor from (batch_size, seq_len, d_model) 
        to (batch_size, num_heads, seq_len, d_k)
        """
        # x shape: (batch_size, seq_len, d_model)
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            query: tensor of shape (batch_size, seq_len_q, d_model)
            key: tensor of shape (batch_size, seq_len_k, d_model)
            value: tensor of shape (batch_size, seq_len_v, d_model)
            mask: optional tensor for attention masking
            
        Returns:
            output: tensor of shape (batch_size, seq_len_q, d_model)
        """
        batch_size = query.size(0)
        
        # 1. Linear projections
        # SPEC: Multi-head attention linear projections (source: page 5, Section 3.2.2)
        q = self.w_q(query)
        k = self.w_k(key)
        v = self.w_v(value)
        
        # 2. Reshape and split into multiple heads
        q = self._transpose_for_scores(q, batch_size)
        k = self._transpose_for_scores(k, batch_size)
        v = self._transpose_for_scores(v, batch_size)
        
        if mask is not None:
            # If mask is 3D (batch_size, seq_len_q, seq_len_k), expand to add head dimension
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
                
        # 3. Scaled Dot-Product Attention across all heads
        # SPEC: Scaled Dot-Product Attention execution (source: page 4, Section 3.2.1)
        x, _ = self.attention(q, k, v, mask=mask)
        
        # 4. Concatenate heads and put through final linear layer
        # SPEC: Concatenating heads and projecting (source: page 5, Section 3.2.2)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, self.d_model)
        
        output = self.w_o(x)
        return output