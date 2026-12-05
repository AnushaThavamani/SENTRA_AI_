import torch
import torch.nn as nn

# SPEC: core_method_description = Evidence found in 1511.06434.pdf, page 2: (Zeiler & Fergus, 2014) showed that by using deconvolutions and filtering the maximal activations, one can find the approximate purpose of each convolution filter in the network. (source: page 2)
# SPEC: training_or_optimization_procedure = Evidence found in 1511.06434.pdf, page 3: 4 DETAILS OF ADVERSARIAL TRAINING We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN) (Yu et al., 2015), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)

class DCGANDiscriminatorBlock(nn.Module):
    """
    Discriminator convolutional block following DCGAN architectural guidelines:
    - Convolution (strided for downsampling instead of pooling, as specified in DCGAN paper).
    - Batch Normalization.
    - LeakyReLU activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, alpha=0.2, use_bn=True):
        super(DCGANDiscriminatorBlock, self).__init__()
        
        # ASSUMED (not in paper): Using standard DCGAN architectural choices (strided convolutions instead of pooling, LeakyReLU with negative slope 0.2, BatchNorm) as described in Section 3 (The Architecture of the Adversarial Networks).
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=not use_bn)
        ]
        
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
            
        layers.append(nn.LeakyReLU(alpha, inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DCGANGeneratorBlock(nn.Module):
    """
    Generator fractional-strided convolutional (deconvolution) block following DCGAN architectural guidelines:
    - Fractional-strided convolution (ConvTranspose2d).
    - Batch Normalization.
    - ReLU activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_bn=True):
        super(DCGANGeneratorBlock, self).__init__()
        
        # ASSUMED (not in paper): Using ConvTranspose2d for upsampling, BatchNorm, and ReLU activations in the generator as specified in Section 3 of DCGAN.
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=not use_bn)
        ]
        
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
            
        layers.append(nn.ReLU(inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)