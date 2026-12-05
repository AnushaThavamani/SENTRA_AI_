"""Baseline A: Monolithic Prompting (Ungrounded GCN implementation)."""
import torch
import torch.nn as nn

class GCN(nn.Module):
    def __init__(self, in_features=64, hidden_dim=32, num_classes=7):  # Ungrounded hidden=32
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x, adj=None):
        if adj is not None:
            x = torch.matmul(adj, x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

if __name__ == "__main__":
    m = GCN()
    x = torch.randn(10, 64)
    print("Baseline A GCN Output:", m(x).shape)
