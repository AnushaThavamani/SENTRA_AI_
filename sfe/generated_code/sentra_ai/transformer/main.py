"""Main CLI execution entry point for Transformer."""
import torch
from model import TransformerEncoder
from train import build_optimizer

if __name__ == "__main__":
    # SPEC: d_model = 512, heads = 8, encoder layers = 6 (source: Attention_Is_All_You_Need.pdf)
    model = TransformerEncoder(d_model=64, num_heads=4, num_layers=2)
    optimizer = build_optimizer(model)
    print(f"Initialized TransformerEncoder with {sum(p.numel() for p in model.parameters()):,} parameters.")
    dummy_input = torch.randn(2, 16, 64)
    out = model(dummy_input)
    print(f"Forward output shape: {out.shape}")
