import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention (MSA) module as specified in ViT Appendix A."""
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        
        # Combined projection for Query, Key, and Value
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        # [B, N, 3 * D] -> [B, N, 3, n_heads, d_h] -> permute to [3, B, n_heads, N, d_h]
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.n_heads, self.d_h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each shape: [B, n_heads, N, d_h]

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.d_h)
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, n_heads, N, N]
        attn_weights = F.softmax(attn_logits, dim=-1)
        
        # Weighted sum over values
        out = torch.matmul(attn_weights, v)  # [B, n_heads, N, d_h]
        out = out.permute(0, 2, 1, 3).reshape(B, N, D)  # Concatenate heads -> [B, N, D]
        
        return self.out_proj(out)


class MLP(nn.Module):
    """Multi-Layer Perceptron (MLP) block with GELU non-linearity."""
    def __init__(self, d_model: int, d_mlp: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_mlp, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerEncoderBlock(nn.Module):
    """Transformer Encoder Block with Pre-LayerNorm and residual connections."""
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.msa = MultiHeadSelfAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_mlp, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Eq. 2: z'_l = MSA(LN(z_{l-1})) + z_{l-1}
        x = x + self.msa(self.norm1(x))
        # Eq. 3: z_l = MLP(LN(z'_l)) + z'_l
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT) model implementation as described in 
    'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale'.
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 1000,
        d_model: int = 768,
        depth: int = 12,
        n_heads: int = 12,
        d_mlp: int = 3072,
        dropout: float = 0.0,
        representation_size: int = None
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.d_model = d_model

        # Number of patches N = (HW / P^2)
        self.n_patches = (img_size // patch_size) ** 2

        # Linear projection of flattened patches (Eq. 1)
        self.patch_embed = nn.Conv2d(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Learnable [class] token and 1D position embeddings (Eq. 1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, d_model))
        self.dropout = nn.Dropout(dropout)

        # Transformer Encoder layers
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_mlp, dropout=dropout)
            for _ in range(depth)
        ])

        # Final LayerNorm (Eq. 4)
        self.norm = nn.LayerNorm(d_model)

        # Classifier head (Pre-training utilizes MLP head, fine-tuning uses a single linear layer)
        if representation_size:
            self.pre_logits = nn.Sequential(
                nn.Linear(d_model, representation_size),
                nn.Tanh()
            )
            head_in_dim = representation_size
        else:
            self.pre_logits = nn.Identity()
            head_in_dim = d_model

        self.head = nn.Linear(head_in_dim, num_classes) if num_classes > 0 else nn.Identity()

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

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        
        # Extract patch embeddings: [B, C, H, W] -> [B, D, H/P, W/P] -> [B, D, N] -> [B, N, D]
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        # Prepend [class] token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add position embeddings (Eq. 1)
        # Note: Position embeddings can be interpolated for higher resolution images
        if x.shape[1] != self.pos_embed.shape[1]:
            x = x + self._interpolate_pos_embed(x.shape[1])
        else:
            x = x + self.pos_embed

        x = self.dropout(x)

        # Pass through Transformer encoder blocks
        for block in self.blocks:
            x = block(x)

        # Final normalization (Eq. 4)
        x = self.norm(x)
        
        # Return the [class] token representation for downstream tasks
        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.pre_logits(x)
        x = self.head(x)
        return x

    def _interpolate_pos_embed(self, seq_len: int) -> torch.Tensor:
        """Handles variable sequence length / higher resolution by bicubic interpolation of position embeddings."""
        N = self.pos_embed.shape[1] - 1
        if seq_len == self.pos_embed.shape[1]:
            return self.pos_embed
        
        # Separate cls token pos embed and spatial pos embeds
        cls_pos_embed = self.pos_embed[:, :1]
        spatial_pos_embed = self.pos_embed[:, 1:]
        
        dim = self.pos_embed.shape[-1]
        old_grid_size = int(math.sqrt(N))
        new_grid_size = int(math.sqrt(seq_len - 1))
        
        # Reshape to [1, old_grid_size, old_grid_size, dim] -> permute to [1, dim, old_grid_size, old_grid_size]
        spatial_pos_embed = spatial_pos_embed.reshape(1, old_grid_size, old_grid_size, dim).permute(0, 3, 1, 2)
        
        new_spatial_pos_embed = F.interpolate(
            spatial_pos_embed,
            size=(new_grid_size, new_grid_size),
            mode='bicubic',
            align_corners=False
        )
        
        # Permute back and reshape: [1, dim, new_grid, new_grid] -> [1, new_grid^2, dim]
        new_spatial_pos_embed = new_spatial_pos_embed.permute(0, 2, 3, 1).reshape(1, new_grid_size * new_grid_size, dim)
        
        return torch.cat((cls_pos_embed, new_spatial_pos_embed), dim=1)


# Preset Configurations matching Table 1 of the paper
def ViT_Base(img_size=224, num_classes=1000, patch_size=16):
    return VisionTransformer(
        img_size=img_size, patch_size=patch_size, num_classes=num_classes,
        d_model=768, depth=12, n_heads=12, d_mlp=3072
    )

def ViT_Large(img_size=224, num_classes=1000, patch_size=16):
    return VisionTransformer(
        img_size=img_size, patch_size=patch_size, num_classes=num_classes,
        d_model=1024, depth=24, n_heads=16, d_mlp=4096
    )

def ViT_Huge(img_size=224, num_classes=1000, patch_size=14):
    return VisionTransformer(
        img_size=img_size, patch_size=patch_size, num_classes=num_classes,
        d_model=1280, depth=32, n_heads=16, d_mlp=5120
    )


if __name__ == "__main__":
    # Quick runnable smoke test verifying execution flow and tensor shapes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Instantiate ViT-Base variant
    model = ViT_Base(img_size=224, patch_size=16, num_classes=1000).to(device)
    
    # Create dummy batch of images: [Batch Size, Channels, Height, Width]
    dummy_images = torch.randn(2, 3, 224, 224).to(device)
    
    # Forward pass
    outputs = model(dummy_images)
    print(f"Input shape: {dummy_images.shape}")
    print(f"Output logits shape: {outputs.shape}")
    print("ViT reproduction implementation successfully executed!")