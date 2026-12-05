import torch
import torch.nn as nn
import torch.nn.functional as F

# SPEC: core_method_description = use this K-localized convolution to define a convolutional neural network on graphs (source: page 2)
# SPEC: core_equations_or_formal_rules = H^(l+1) = sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)}) (source: page 2)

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
        # ASSUMED (not in paper): Xavier/Glorot uniform initialization for weights - standard practice for stable convergence
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        Forward pass of the Graph Convolutional layer.
        
        Args:
            x (torch.Tensor): Node feature tensor of shape (N, in_features)
            adj (torch.Tensor): Normalized adjacency matrix \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} of shape (N, N)
            
        Returns:
            torch.Tensor: Output node representations of shape (N, out_features)
        """
        # H^(l) W^(l)
        support = torch.mm(x, self.weight)
        
        # \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^(l) W^(l)
        # Note: adj is assumed to already incorporate self-loops and symmetric normalization as per spec
        output = torch.spmm(adj, support)
        
        if self.bias is not None:
            output = output + self.bias
            
        return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'