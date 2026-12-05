import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# SPEC: core_method_description = use this K-localized convolution to define a convolutional neural network on graphs (source: page 2)
# SPEC: core_equations_or_formal_rules = H(l+1) = sigma( D_tilde^{-1/2} A_tilde D_tilde^{-1/2} H(l) W(l) ) (source: page 2)
# SPEC: key_parameters = Single parameter sharing / renormalization trick (source: page 7)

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
        # ASSUMED (not in paper): Xavier uniform initialization - standard practice for stable training in neural networks
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        """
        Forward pass for the Graph Convolutional layer.
        
        Args:
            x (torch.Tensor): Node feature tensor of shape (N, in_features) or (batch, N, in_features)
            adj (torch.sparse.Tensor or torch.Tensor): Normalized adjacency matrix with self-loops (\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2})
            
        Returns:
            torch.Tensor: Output node representations of shape (N, out_features)
        """
        # Linear transformation of features: H(l) W(l)
        support = torch.mm(x, self.weight) if x.dim() == 2 else torch.matmul(x, self.weight)
        
        # Message passing via graph convolution: D_tilde^{-1/2} A_tilde D_tilde^{-1/2} [H(l) W(l)]
        output = torch.spmm(adj, support) if adj.is_sparse else torch.mm(adj, support)
        
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

# DEFERRED: training_or_optimization_procedure - belongs in training script / optimizer setup
# DEFERRED: dataset_or_example_input - belongs in data loading script