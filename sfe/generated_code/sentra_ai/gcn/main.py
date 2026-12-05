"""GCN execution and training loop entrypoint."""
import torch
import torch.nn as nn
from model import GCN

def build_gcn_optimizer(model):
    # SPEC: lr = 0.01 (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
    # SPEC: weight decay = 5e-4 (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
    return torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

if __name__ == "__main__":
    model = GCN(in_features=64, hidden_dim=16, num_classes=7)
    opt = build_gcn_optimizer(model)
    print(f"GCN created with {sum(p.numel() for p in model.parameters()):,} parameters.")
    dummy_x = torch.randn(10, 64)
    dummy_adj = torch.eye(10)
    out = model(dummy_x, dummy_adj)
    print(f"GCN output shape: {out.shape}")
