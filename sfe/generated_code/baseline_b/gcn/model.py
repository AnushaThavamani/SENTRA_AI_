"""Baseline B: Unguarded RAG (GCN implementation without guardrail verification)."""
import torch
import torch.nn as nn

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features) * 0.1)

    def forward(self, x, adj):
        return torch.matmul(adj, torch.matmul(x, self.weight))

class GCN(nn.Module):
    def __init__(self, in_features=64, hidden_dim=16, num_classes=7, dropout=0.5):
        super().__init__()
        self.gc1 = GraphConvolution(in_features, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, num_classes)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj=None):
        if adj is None:
            n_nodes = x.shape[-2] if x.dim() >= 2 else x.shape[0]
            adj = torch.eye(n_nodes)
        x = self.drop(self.relu(self.gc1(x, adj)))
        return self.gc2(x, adj)
