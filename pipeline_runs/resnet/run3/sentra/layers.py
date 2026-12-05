import torch
import torch.nn as nn

# SPEC: core_method_description = Evidence found in 1511.06434.pdf, page 2: (Zeiler & Fergus, 2014) showed that by using deconvolutions and filtering the maximal activations, one can find the approximate purpose of each convolution filter in the network. (source: page 2)
# SPEC: training_or_optimization_procedure = Evidence found in 1511.06434.pdf, page 3: 4 DETAILS OF ADVERSARIAL TRAINING We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN) (Yu et al., 2015), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)

class DCGANDiscriminatorBlock(nn.Module):
    """
    Discriminator block containing a convolution, batch normalization (except first layer),
    and LeakyReLU activation as specified for DCGANs in 1511.06434.pdf.
    """
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_bn=True):
        super(DCGANDiscriminatorBlock, self).__init__()
        
        # ASSUMED (not in paper): Standard DCGAN discriminator uses strided convolutions instead of pooling.
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn)
        ]
        
        if use_bn:
            # ASSUMED (not in paper): BatchNorm2d momentum 0.1 and eps 1e-5 as standard PyTorch defaults.
            layers.append(nn.BatchNorm2d(out_channels))
            
        # ASSUMED (not in paper): LeakyReLU with negative slope 0.2 as specified in DCGAN paper.
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DCGANGeneratorBlock(nn.Module):
    """
    Generator block containing a transposed convolution (deconvolution), batch normalization,
    and ReLU activation as specified for DCGANs in 1511.06434.pdf.
    """
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_bn=True):
        super(DCGANGeneratorBlock, self).__init__()
        
        # SPEC: core_method_description = using deconvolutions (source: page 2)
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn)
        ]
        
        if use_bn:
            # ASSUMED (not in paper): BatchNorm2d momentum 0.1 and eps 1e-5 as standard PyTorch defaults.
            layers.append(nn.BatchNorm2d(out_channels))
            
        # ASSUMED (not in paper): ReLU activation for generator intermediate layers.
        layers.append(nn.ReLU(inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)