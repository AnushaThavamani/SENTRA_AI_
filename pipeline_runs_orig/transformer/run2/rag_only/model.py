import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. Positional Encoding (Section 3.5)
# ==============================================================================
class PositionalEncoding(nn.Module):
    """
    Implements sinusoidal positional encoding:
    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0) # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ==============================================================================
# 2. Scaled Dot-Product Attention & Multi-Head Attention (Section 3.2)
# ==============================================================================
def scaled_dot_product_attention(query: torch.Tensor, 
                                 key: torch.Tensor, 
                                 value: torch.Tensor, 
                                 mask: torch.Tensor = None) -> tuple:
    """
    Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    if mask is not None:
        # Mask positions where mask == 0 (or fill with -1e9 for padding/causal masks)
        scores = scores.masked_fill(mask == 0, -1e9)
        
    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, value)
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism from Section 3.2.2.
    """
    def __init__(self, d_model: int, h: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"
        
        self.d_k = d_model // h
        self.h = h
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        batch_size = query.size(0)
        
        # 1. Linear projections and reshape to separate heads: (batch, seq_len, h, d_k) -> transpose to (batch, h, seq_len, d_k)
        Q = self.w_q(query).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        
        # 2. Apply attention on all projected vectors in parallel
        if mask is not None:
            # If mask is 2D or 3D, expand/broadcast properly for multi-head attention
            if mask.dim() == 3:
                mask = mask.unsqueeze(1) # (batch, 1, seq_len, seq_len)
        
        x, _ = scaled_dot_product_attention(Q, K, V, mask)
        
        # 3. Concatenate heads and put through final linear layer
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.w_o(x)


# ==============================================================================
# 3. Position-wise Feed-Forward Networks (Section 3.3)
# ==============================================================================
class PositionwiseFeedForward(nn.Module):
    """
    FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ==============================================================================
# 4. Encoder and Decoder Layers & Stacks (Section 3.1)
# ==============================================================================
class EncoderLayer(nn.Module):
    """
    Encoder layer with self-attention and position-wise FFN, 
    with residual connections and layer normalization (LayerNorm(x + Sublayer(x))).
    """
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Sub-layer 1: Multi-head self-attention
        _x = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sub-layer 2: Position-wise feed-forward network
        _x = self.ffn(x)
        x = self.norm2(x + self.dropout2(_x))
        return x


class DecoderLayer(nn.Module):
    """
    Decoder layer with masked self-attention, encoder-decoder cross-attention, 
    and position-wise FFN.
    """
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        # Sub-layer 1: Masked self-attention
        _x = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sub-layer 2: Encoder-Decoder cross-attention
        _x = self.cross_attn(query=x, key=memory, value=memory, mask=src_mask)
        x = self.norm2(x + self.dropout2(_x))
        
        # Sub-layer 3: Position-wise FFN
        _x = self.ffn(x)
        x = self.norm3(x + self.dropout3(_x))
        return x


# ==============================================================================
# 5. Full Transformer Architecture (Section 3.1)
# ==============================================================================
class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size: int, N: int, d_model: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        # Scale embeddings by sqrt(d_model) as noted in the original implementation details
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_embedding(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size: int, N: int, d_model: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_embedding(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class Transformer(nn.Module):
    """
    The full Transformer sequence-to-sequence model comprising Encoder and Decoder stacks.
    """
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, N: int = 6, 
                 d_model: int = 512, h: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.encoder = TransformerEncoder(src_vocab_size, N, d_model, h, d_ff, dropout)
        self.decoder = TransformerDecoder(tgt_vocab_size, N, d_model, h, d_ff, dropout)
        self.out = nn.Linear(d_model, tgt_vocab_size)
        
        # Parameter initialization (Xavier uniform / Glorot)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        # (batch, 1, 1, seq_len)
        return (src != pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        # Padding mask + Causal mask
        batch_size, tgt_len = tgt.size()
        pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2) # (batch, 1, 1, tgt_len)
        causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool() # (tgt_len, tgt_len)
        return pad_mask & causal_mask

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_pad_idx: int = 0, tgt_pad_idx: int = 0) -> torch.Tensor:
        src_mask = self.make_src_mask(src, src_pad_idx)
        tgt_mask = self.make_tgt_mask(tgt, tgt_pad_idx)
        
        memory = self.encoder(src, src_mask)
        out = self.decoder(tgt, memory, src_mask, tgt_mask)
        return self.out(out)


# ==============================================================================
# 6. Sanity Check / Run Verification
# ==============================================================================
if __name__ == "__main__":
    print("Initializing Transformer (Base Model Specifications)...")
    
    # Configure according to Table 3 Base Spec: N=6, d_model=512, d_ff=2048, h=8
    src_vocab = 1000
    tgt_vocab = 1000
    model = Transformer(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        N=6,
        d_model=512,
        h=8,
        d_ff=2048,
        dropout=0.1
    )
    
    # Dummy Batch
    batch_size = 2
    src_len = 10
    tgt_len = 12
    
    src = torch.randint(1, src_vocab, (batch_size, src_len))
    tgt = torch.randint(1, tgt_vocab, (batch_size, tgt_len))
    
    # Forward pass
    output = model(src, tgt)
    
    print(f"Input source shape: {src.shape}")
    print(f"Input target shape: {tgt.shape}")
    print(f"Output logits shape: {output.shape}")
    
    expected_shape = (batch_size, tgt_len, tgt_vocab)
    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"
    print("Verification Successful! Transformer architecture executed correctly.")