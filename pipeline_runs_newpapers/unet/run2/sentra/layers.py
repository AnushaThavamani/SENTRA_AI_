import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# SPEC: core_equations_or_formal_rules = H(l+1) = sigma(D_tilde^(-1/2) * A_tilde * D_tilde^(-1/2) * H(l) * W(l)) (source: semisupervised.pdf, page 2)
class GraphConvolution(nn.Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        # ASSUMED (not in paper): Xavier uniform initialization - standard practice for neural network weights
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        """
        Forward pass for Graph Convolution.
        
        Args:
            input: Node feature matrix of shape (N, in_features) or (B, N, in_features)
            adj: Normalized adjacency matrix (D_tilde^(-1/2) * A_tilde * D_tilde^(-1/2)) of shape (N, N) or (B, N, N)
        """
        # H^(l) * W^(l)
        support = torch.matmul(input, self.weight)
        
        # D_tilde^(-1/2) * A_tilde * D_tilde^(-1/2) * (H^(l) * W^(l))
        if adj.dim() == 3 and support.dim() == 2:
            # Handle batched adjacency with unbatched support if needed, or vice-versa
            output = torch.bmm(adj, support.unsqueeze(0).expand(adj.size(0), -1, -1))
        elif adj.dim() == 2 and support.dim() == 3:
            output = torch.matmul(adj, support)
        elif adj.dim() == 3 and support.dim() == 3:
            output = torch.bmm(adj, support)
        else:
            output = torch.matmul(adj, support)
            
        if self.bias is not None:
            output = output + self.bias
        return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
            + str(self.in_features) + ' -> ' \
            + str(self.out_features) + ')'