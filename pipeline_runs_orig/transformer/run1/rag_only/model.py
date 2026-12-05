import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. POSITIONAL ENCODING (Section 3.5)
# ==============================================================================
class PositionalEncoding(nn.Module):
    """
    Implements sinusoidal positional encodings as described in Section 3.5.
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
# 2. SCALED DOT-PRODUCT ATTENTION & MULTI-HEAD ATTENTION (Section 3.2)
# ==============================================================================
class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention: Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    """
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module projecting queries, keys, and values h times.
    """
    def __init__(self, d_model: int, h: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % h == 0
        
        self.d_k = d_model // h
        self.h = h
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                mask: torch.Tensor = None) -> torch.Tensor:
        batch_size = q.size(0)
        
        # 1. Linear projections and reshape for multi-head: (batch, seq_len, h, d_k) -> (batch, h, seq_len, d_k)
        query = self.w_q(q).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        key = self.w_k(k).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        value = self.w_v(v).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        
        # Expand mask for heads if provided
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1) # (batch, 1, seq_len, seq_len)
                
        # 2. Apply scaled dot-product attention
        x, _ = self.attention(query, key, value, mask=mask)
        
        # 3. Concatenate and project back
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.w_o(x)


# ==============================================================================
# 3. POSITION-WISE FEED-FORWARD NETWORKS (Section 3.3)
# ==============================================================================
class PositionwiseFeedForward(nn.Module):
    """
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


# ==============================================================================
# 4. ENCODER AND DECODER LAYERS (Section 3.1)
# ==============================================================================
class EncoderLayer(nn.Module):
    """
    Encoder layer: Multi-Head Self-Attention + Position-wise FFN with Residuals & LayerNorm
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
        # Sublayer 1: Multi-Head Self-Attention
        _x = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sublayer 2: Position-wise FFN
        _x = self.ffn(x)
        x = self.norm2(x + self.dropout2(_x))
        return x


class DecoderLayer(nn.Module):
    """
    Decoder layer: Masked Self-Attention + Encoder-Decoder Attention + FFN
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

    def forward(self, x: torch.Tensor, memory: torch.Tensor, 
                src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        # Sublayer 1: Masked Self-Attention
        _x = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # Sublayer 2: Encoder-Decoder Attention
        _x = self.cross_attn(x, memory, memory, src_mask)
        x = self.norm2(x + self.dropout2(_x))
        
        # Sublayer 3: Position-wise FFN
        _x = self.ffn(x)
        x = self.norm3(x + self.dropout3(_x))
        return x


# ==============================================================================
# 5. FULL TRANSFORMER ARCHITECTURE (Section 3.1 & Figure 1)
# ==============================================================================
class Encoder(nn.Module):
    def __init__(self, vocab_size: int, N: int, d_model: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, src: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Scale embedding by sqrt(d_model) as specified in paper Section 3.4
        x = self.embed(src) * math.sqrt(self.d_model)
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, N: int, d_model: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, 
                src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embed(tgt) * math.sqrt(self.d_model)
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class Transformer(nn.Module):
    """
    Full Transformer Encoder-Decoder Architecture (Vaswani et al., 2017)
    """
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, N: int = 6, 
                 d_model: int = 512, h: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, N, d_model, h, d_ff, dropout)
        self.decoder = Decoder(tgt_vocab_size, N, d_model, h, d_ff, dropout)
        self.out = nn.Linear(d_model, tgt_vocab_size)

        # Weight tying option (sometimes used, but we explicitly initialize standard linear head)
        self._init_parameters()

    def _init_parameters(self):
        # Xavier uniform initialization as common practice for Transformer
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
        # src: (batch, seq_len)
        return (src != pad_idx).unsqueeze(1).unsqueeze(2) # (batch, 1, 1, seq_len)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tgt.size()
        # Subsequent mask for auto-regressive decoding
        subsequent_mask = torch.triu(torch.ones((seq_len, seq_len), device=tgt.device), diagonal=1).bool()
        return ~subsequent_mask # (seq_len, seq_len) -> True where allowed to attend

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, 
                src_pad_idx: int = 0) -> torch.Tensor:
        src_mask = self.make_src_mask(src, src_pad_idx)
        tgt_mask = self.make_tgt_mask(tgt)
        
        memory = self.encoder(src, src_mask)
        output = self.decoder(tgt, memory, src_mask, tgt_mask)
        return self.out(output)


# ==============================================================================
# 6. VERIFICATION / SMOKE TEST
# ==============================================================================
if __name__ == "__main__":
    print("Initializing Transformer Base Model (Vaswani et al., 2017)...")
    
    SRC_VOCAB = 10000
    TGT_VOCAB = 10000
    BATCH_SIZE = 2
    SRC_LEN = 15
    TGT_LEN = 10

    # Instantiate model using Table 3 base configuration specifications
    model = Transformer(
        src_vocab_size=SRC_VOCAB,
        tgt_vocab_size=TGT_VOCAB,
        N=6,
        d_model=512,
        h=8,
        d_ff=2048,
        dropout=0.1
    )

    # Dummy inputs simulating source tokens and target input tokens (shifted right)
    src = torch.randint(1, SRC_VOCAB, (BATCH_SIZE, SRC_LEN))
    tgt = torch.randint(1, TGT_VOCAB, (BATCH_SIZE, TGT_LEN))

    # Forward pass
    logits = model(src, tgt)
    
    print(f"Source shape: {src.shape}")
    print(f"Target shape: {tgt.shape}")
    print(f"Output logits shape: {logits.shape}")
    
    # Assert correct output shape: [batch_size, tgt_len, tgt_vocab_size]
    assert logits.shape == (BATCH_SIZE, TGT_LEN, TGT_VOCAB)
    print("Forward pass successful! Model architecture implemented correctly.")