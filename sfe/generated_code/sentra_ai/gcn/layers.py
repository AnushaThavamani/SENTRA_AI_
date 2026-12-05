"""GCN Layer wrappers with non-linear activations and dropout."""
import torch
import torch.nn as nn
from graph_conv import GraphConvolution

class GCNLayerBlock(nn.Module):
    """GCN layer wrapped with activation and dropout regularization."""
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.5, activation=nn.ReLU()):
        super().__init__()
        # SPEC: dropout = 0.5 (source: Semi_Supervised_Classification_with_GCN.pdf, Page 7)
        self.conv = GraphConvolution(in_features, out_features)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x, adj):
        x = self.conv(x, adj)
        if self.activation is not None:
            x = self.activation(x)
        return self.dropout(x)
