import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention (MSA) module as defined in Vaswani et al. (2017) and ViT.
    """
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x):
        B, N, C = x.shape
        # [B, N, 3 * C] -> [B, N, 3, num_heads, head_dim] -> [3, B, num_heads, N, head_dim]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each shape: [B, num_heads, N, head_dim]

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)

        # [B, num_heads, N, head_dim] -> [B, N, embed_dim]
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class MLP(nn.Module):
    """
    MLP block consisting of two linear layers with a GELU non-linearity.
    """
    def __init__(self, in_features, hidden_features, out_features=None, dropout=0.0):
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class TransformerEncoderBlock(nn.Module):
    """
    Transformer Encoder Block containing LayerNorm, MSA, Residual connection, LayerNorm, and MLP.
    """
    def __init__(self, embed_dim, num_heads, mlp_hidden_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_hidden_dim, embed_dim, dropout=dropout)

    def forward(self, x):
        # Eq. 2 & 3
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT) model implementation based on Dosovitskiy et al. (2021).
    """
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1000,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_hidden_dim=3072,
        dropout=0.0,
        emb_dropout=0.0
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        # Patch embedding via 2D convolution (equivalent to flattening patches and linear projection)
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        
        num_patches = (img_size // patch_size) ** 2
        
        # Learnable [class] token and 1D position embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=emb_dropout)

        # Transformer Encoder blocks
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_hidden_dim=mlp_hidden_dim,
                dropout=dropout
            ) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        
        # Classifier head (Pre-training: MLP with 1 hidden layer or fine-tuning: single linear layer)
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        B = x.shape[0]
        # Linear projection of flattened patches: [B, C, H, W] -> [B, D, H/P, W/P] -> [B, N, D]
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        # Prepend [class] token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add positional embeddings
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Apply Transformer encoder blocks
        for block in self.blocks:
            x = block(x)

        # Layer normalization (Eq. 4)
        x = self.norm(x)
        
        # Return the state of the [class] token for classification
        return x[:, 0]

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

def ViT_Base(num_classes=1000, img_size=224):
    """ViT-Base/16 configuration (86M params)"""
    return VisionTransformer(
        img_size=img_size, patch_size=16, embed_dim=768, depth=12,
        num_heads=12, mlp_hidden_dim=3072, num_classes=num_classes
    )

def ViT_Large(num_classes=1000, img_size=224):
    """ViT-Large/16 configuration (307M params)"""
    return VisionTransformer(
        img_size=img_size, patch_size=16, embed_dim=1024, depth=24,
        num_heads=16, mlp_hidden_dim=4096, num_classes=num_classes
    )

def ViT_Huge(num_classes=1000, img_size=224):
    """ViT-Huge/14 configuration (632M params)"""
    return VisionTransformer(
        img_size=img_size, patch_size=14, embed_dim=1280, depth=32,
        num_heads=16, mlp_hidden_dim=5120, num_classes=num_classes
    )

# --- Runnable Verification Script ---
if __name__ == "__main__":
    print("Initializing ViT-Base model for verification...")
    model = ViT_Base(num_classes=10, img_size=224)
    model.eval()
    
    # Create a dummy batch of images: [Batch Size=2, Channels=3, Height=224, Width=224]
    dummy_input = torch.randn(2, 3, 224, 224)
    
    with torch.no_grad():
        output = model(dummy_input)
        
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (2, 10), f"Expected shape (2, 10), got {output.shape}"
    print("Vision Transformer implementation successfully verified!")