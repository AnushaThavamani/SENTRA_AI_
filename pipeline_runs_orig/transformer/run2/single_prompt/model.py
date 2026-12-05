import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """
    Implements the sinusoidal positional encoding from Section 3.5.
    PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1)]
        return x


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention:
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, v)
        return output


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
        
        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        batch_size = q.size(0)
        
        # 1. Linear projections and reshape for multi-head: [batch_size, seq_len, h, d_k] -> [batch_size, h, seq_len, d_k]
        q = self.w_q(q).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        k = self.w_k(k).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        
        # 2. Apply scaled dot-product attention
        if mask is not None:
            # If mask is 2D or 3D, expand appropriately for heads: [batch_size, 1, seq_len, seq_len]
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
        
        x = self.attention(q, k, v, mask)
        
        # 3. Concatenate and project back
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.w_o(x)


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Networks from Section 3.3.
    FFN(x) = max(0, x W1 + b1) W2 + b2
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """
    Encoder Layer composed of self-attention and position-wise feed-forward networks
    with residual connections and layer normalization.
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
        # Sublayer 1: Multi-head self-attention
        _x = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sublayer 2: Position-wise feed-forward
        _x = self.ffn(x)
        x = self.norm2(x + self.dropout2(_x))
        
        return x


class DecoderLayer(nn.Module):
    """
    Decoder Layer composed of masked self-attention, encoder-decoder attention,
    and position-wise feed-forward networks with residual connections and layer norm.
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
        # Sublayer 1: Masked self-attention
        _x = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sublayer 2: Encoder-decoder attention (cross-attention)
        _x = self.cross_attn(q=x, k=memory, v=memory, mask=src_mask)
        x = self.norm2(x + self.dropout2(_x))
        
        # Sublayer 3: Position-wise feed-forward
        _x = self.ffn(x)
        x = self.norm3(x + self.dropout3(_x))
        
        return x


class Encoder(nn.Module):
    """
    Transformer Encoder stack of N identical layers.
    """
    def __init__(self, vocab_size: int, d_model: int, N: int, h: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, src: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Scale embedding by sqrt(d_model) as specified in Section 3.4
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_emb(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    """
    Transformer Decoder stack of N identical layers.
    """
    def __init__(self, vocab_size: int, d_model: int, N: int, h: int, d_ff: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_emb(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class Transformer(nn.Module):
    """
    The complete Transformer architecture (Encoder-Decoder) from "Attention Is All You Need".
    """
    def __init__(self, 
                 src_vocab_size: int, 
                 tgt_vocab_size: int, 
                 d_model: int = 512, 
                 N: int = 6, 
                 h: int = 8, 
                 d_ff: int = 2048, 
                 dropout: float = 0.1, 
                 max_len: int = 5000):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, N, h, d_ff, dropout, max_len)
        self.decoder = Decoder(tgt_vocab_size, d_model, N, h, d_ff, dropout, max_len)
        self.out = nn.Linear(d_model, tgt_vocab_size)
        
        # Weight sharing option between decoder embedding and pre-softmax linear transformation (Section 3.4)
        # self.out.weight = self.decoder.embedding.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        """
        Creates padding mask for encoder: [batch_size, 1, 1, src_len]
        """
        src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask

    def make_tgt_mask(self, tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        """
        Creates combined padding and subsequent (causal) mask for decoder: [batch_size, 1, tgt_len, tgt_len]
        """
        batch_size, tgt_len = tgt.size()
        # Causal mask: upper triangle of ones, inverted
        subsequent_mask = torch.triu(torch.ones((tgt_len, tgt_len), device=tgt.device), diagonal=1).bool()
        subsequent_mask = ~subsequent_mask
        subsequent_mask = subsequent_mask.unsqueeze(0).unsqueeze(1)  # [1, 1, tgt_len, tgt_len]
        
        tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, tgt_len]
        
        tgt_mask = tgt_pad_mask & subsequent_mask
        return tgt_mask

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_pad_idx: int = 0, tgt_pad_idx: int = 0) -> torch.Tensor:
        src_mask = self.make_src_mask(src, src_pad_idx)
        tgt_mask = self.make_tgt_mask(tgt, tgt_pad_idx)
        
        memory = self.encoder(src, src_mask)
        output = self.decoder(tgt, memory, src_mask, tgt_mask)
        logits = self.out(output)
        return logits


if __name__ == "__main__":
    # Test instantiation and a forward pass with dummy data to verify shapes and correctness.
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    batch_size = 2
    src_len = 10
    tgt_len = 12

    src = torch.randint(1, src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(1, tgt_vocab_size, (batch_size, tgt_len))

    # Instantiate the base model configuration
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=512,
        N=6,
        h=8,
        d_ff=2048,
        dropout=0.1
    )

    model.eval()
    with torch.no_grad():
        logits = model(src, tgt)

    print("Transformer forward pass successful!")
    print(f"Source shape: {src.shape}")
    print(f"Target shape: {tgt.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Expected logits shape: ({batch_size}, {tgt_len}, {tgt_vocab_size})")
    assert logits.shape == (batch_size, tgt_len, tgt_vocab_size), "Shape mismatch!"