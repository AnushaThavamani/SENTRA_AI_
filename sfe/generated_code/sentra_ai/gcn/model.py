"""Two-layer Graph Convolutional Network Architecture."""
import torch
import torch.nn as nn
from graph_conv import GraphConvolution

# SPEC: two layers GCN architecture (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
# SPEC: hidden = 16 (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
# SPEC: dropout = 0.5 (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
class GCN(nn.Module):
    """Two-layer GCN for semi-supervised node classification."""
    def __init__(self, in_features: int = 64, hidden_dim: int = 16, num_classes: int = 7, dropout: float = 0.5):
        super().__init__()
        # SPEC: hidden = 16 (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
        # SPEC: dropout = 0.5 (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
        self.gc1 = GraphConvolution(in_features, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.gc2 = GraphConvolution(hidden_dim, num_classes)

    def forward(self, x, adj=None):
        if adj is None:
            n_nodes = x.shape[-2] if x.dim() >= 2 else x.shape[0]
            adj = torch.eye(n_nodes)
        x = self.relu(self.gc1(x, adj))
        x = self.dropout(x)
        x = self.gc2(x, adj)
        return x
