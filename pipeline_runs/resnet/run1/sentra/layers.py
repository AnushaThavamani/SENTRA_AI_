import torch
import torch.nn as nn

# SPEC: core_method_description = Evidence found in 1511.06434.pdf, page 2: (Zeiler & Fergus, 2014) showed that by using deconvolutions and filtering the maximal activations, one can find the approximate purpose of each convolution filter in the network. (source: page 2)
# SPEC: training_or_optimization_procedure = Evidence found in 1511.06434.pdf, page 3: 4 DETAILS OF ADVERSARIAL TRAINING We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN) (Yu et al., 2015), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)

class DCGANDiscriminatorBlock(nn.Module):
    """
    Discriminator convolutional block following DCGAN architecture guidelines:
    - Convolution / Strided Convolution
    - Batch Normalization (except for the first layer, typically handled in model definition)
    - LeakyReLU activation (slope 0.2 as per standard DCGAN practice)
    """
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_bn=True, slope=0.2):
        super(DCGANDiscriminatorBlock, self).__init__()
        # ASSUMED (not in paper): Standard DCGAN uses kernel_size=4, stride=2, padding=1 for downsampling blocks.
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=not use_bn)
        ]
        if use_bn:
            # ASSUMED (not in paper): BatchNorm2d momentum 0.1 and eps 1e-5 as standard PyTorch default for DCGAN.
            layers.append(nn.BatchNorm2d(out_channels))
        
        # ASSUMED (not in paper): LeakyReLU with negative slope 0.2 specified in DCGAN paper text.
        layers.append(nn.LeakyReLU(slope, inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DCGANGeneratorBlock(nn.Module):
    """
    Generator fractional-strided convolutional (deconvolution) block following DCGAN architecture guidelines:
    - ConvTranspose2d (deconvolution)
    - Batch Normalization
    - ReLU activation (for all layers except output, handled in model definition)
    """
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_bn=True):
        super(DCGANGeneratorBlock, self).__init__()
        # ASSUMED (not in paper): Standard DCGAN uses ConvTranspose2d with kernel=4, stride=2, padding=1 for upsampling.
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=not use_bn)
        ]
        if use_bn:
            # ASSUMED (not in paper): BatchNorm2d is applied across generator hidden layers.
            layers.append(nn.BatchNorm2d(out_channels))
            
        # ASSUMED (not in paper): ReLU activation for generator hidden layers.
        layers.append(nn.ReLU(inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)