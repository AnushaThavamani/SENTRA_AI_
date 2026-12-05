"""Graph Convolutional layer with spectral Chebyshev approximation."""
import math
import torch
import torch.nn as nn

# SPEC: core_method_description = Graph Convolutional Layer (source: Semi_Supervised_Classification_with_GCN.pdf, Page 2)
# SPEC: renormalization trick A_tilde = A + I_N (source: Semi_Supervised_Classification_with_GCN.pdf, Page 3)
class GraphConvolution(nn.Module):
    """Spectral Graph Convolution: Z = D_tilde^-1/2 * A_tilde * D_tilde^-1/2 * X * W"""
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        # Support dense or sparse adjacency multiplication
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj, support)
        if self.bias is not None:
            return output + self.bias
        return output
