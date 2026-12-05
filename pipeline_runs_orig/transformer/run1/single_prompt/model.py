import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """
    Implements sinusoidal positional encoding from Section 3.5.
    PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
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
        
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention (Section 3.2.1):
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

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
    Multi-Head Attention (Section 3.2.2):
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
    """
    def __init__(self, d_model: int, h: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"
        
        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h
        self.d_v = d_model // h

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        batch_size = q.size(0)

        # 1. Linear projections and split into h heads: [batch_size, seq_len, h, d_k] -> [batch_size, h, seq_len, d_k]
        q = self.w_q(q).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        k = self.w_k(k).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(batch_size, -1, self.h, self.d_v).transpose(1, 2)

        # 2. Apply scaled dot-product attention across all heads in parallel
        if mask is not None:
            # If mask is 2D/3D, expand to match multi-head attention tensor shape [batch_size, 1, seq_len, seq_len]
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            elif mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(1)

        x = self.attention(q, k, v, mask=mask)

        # 3. Concatenate heads and put through final linear layer
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.w_o(x)


class PositionWiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Networks (Section 3.3):
    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """
    Encoder Layer (Section 3.1):
    Composed of multi-head self-attention and position-wise feed-forward network,
    each with residual connection and layer normalization: LayerNorm(x + Sublayer(x))
    """
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout=dropout)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout=dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Sub-layer 1: Multi-head self-attention
        _x = self.self_attn(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sub-layer 2: Position-wise Feed-Forward Network
        _x = self.ffn(x)
        x = self.norm2(x + self.dropout2(_x))
        return x


class DecoderLayer(nn.Module):
    """
    Decoder Layer (Section 3.1):
    Composed of masked multi-head self-attention, encoder-decoder multi-head attention,
    and position-wise feed-forward network, each with residual connection and layer normalization.
    """
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout=dropout)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout=dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        # Sub-layer 1: Masked multi-head self-attention
        _x = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sub-layer 2: Encoder-decoder attention (cross-attention)
        _x = self.cross_attn(q=x, k=memory, v=memory, mask=src_mask)
        x = self.norm2(x + self.dropout2(_x))
        
        # Sub-layer 3: Position-wise Feed-Forward Network
        _x = self.ffn(x)
        x = self.norm3(x + self.dropout3(_x))
        return x


class Encoder(nn.Module):
    """
    Encoder stack (Section 3.1): N = 6 identical layers.
    """
    def __init__(self, vocab_size: int, d_model: int, N: int, h: int, d_ff: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout=dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, src: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Multiply embedding weights by sqrt(d_model) as specified in Section 3.4
        x = self.embed(src) * math.sqrt(self.d_model)
        x = self.pos_embed(x)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.norm(x)


class Decoder(nn.Module):
    """
    Decoder stack (Section 3.1): N = 6 identical layers.
    """
    def __init__(self, vocab_size: int, d_model: int, N: int, h: int, d_ff: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, h, d_ff, dropout=dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embed(tgt) * math.sqrt(self.d_model)
        x = self.pos_embed(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        return self.norm(x)


class Transformer(nn.Module):
    """
    The full Transformer architecture (Encoder-Decoder) as described in Section 3,
    complete with weight sharing between the output embedding and pre-softmax linear transformation (Section 3.4).
    """
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 512, N: int = 6, h: int = 8, 
                 d_ff: int = 2048, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, N, h, d_ff, max_len, dropout=dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, N, h, d_ff, max_len, dropout=dropout)
        self.out = nn.Linear(d_model, tgt_vocab_size)

        # Weight sharing between target embedding and pre-softmax linear layer (Section 3.4)
        # Assuming src_vocab_size == tgt_vocab_size or shared embeddings. If distinct, handle accordingly.
        if src_vocab_size == tgt_vocab_size:
            self.out.weight = self.decoder.embed.weight

        # Initialize parameters with Glorot / fan-avg
        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        # src shape: [batch_size, src_len]
        # returns mask: [batch_size, 1, 1, src_len]
        mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
        return mask

    def make_tgt_mask(self, tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        # tgt shape: [batch_size, tgt_len]
        batch_size, tgt_len = tgt.size()
        # Padding mask
        pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2) # [batch_size, 1, 1, tgt_len]
        # Subsequent mask (prevent looking into the future)
        subsequent_mask = torch.triu(torch.ones((tgt_len, tgt_len), device=tgt.device), diagonal=1).bool()
        subsequent_mask = ~subsequent_mask # [tgt_len, tgt_len], True where valid
        subsequent_mask = subsequent_mask.unsqueeze(0).unsqueeze(1) # [1, 1, tgt_len, tgt_len]
        
        return pad_mask & subsequent_mask

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_pad_idx: int = 0, tgt_pad_idx: int = 0) -> torch.Tensor:
        src_mask = self.make_src_mask(src, pad_idx=src_pad_idx)
        tgt_mask = self.make_tgt_mask(tgt, pad_idx=tgt_pad_idx)
        
        memory = self.encoder(src, mask=src_mask)
        output = self.decoder(tgt, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        logits = self.out(output)
        return logits


if __name__ == "__main__":
    # Test project execution and basic shape checks
    torch.manual_seed(42)
    src_vocab = 32000
    tgt_vocab = 32000
    batch_size = 2
    src_len = 10
    tgt_len = 12

    src = torch.randint(2, src_vocab, (batch_size, src_len))
    tgt = torch.randint(2, tgt_vocab, (batch_size, tgt_len))

    # Instantiate Transformer Base Model
    model = Transformer(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        d_model=512,
        N=6,
        h=8,
        d_ff=2048,
        dropout=0.1
    )

    logits = model(src, tgt[:, :-1]) # Standard teacher-forcing setup
    print("Transformer model successfully initialized and executed!")
    print(f"Input source shape: {src.shape}")
    print(f"Input