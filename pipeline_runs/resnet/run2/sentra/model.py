import torch
import torch.nn as nn
from layers import DCGANDiscriminatorBlock, DCGANGeneratorBlock

# SPEC: core_method_description = Evidence found in 1511.06434.pdf, page 2: (Zeiler & Fergus, 2014) showed that by using deconvolutions and filtering the maximal activations, one can find the approximate purpose of each convolution filter in the network. (source: page 2)
# SPEC: training_or_optimization_procedure = Evidence found in 1511.06434.pdf, page 3: 4 DETAILS OF ADVERSARIAL TRAINING We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN) (Yu et al., 2015), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)
# SPEC: key_parameters = Evidence found in 1511.06434.pdf, page 6: for all hyperparameter and model selection. (source: page 6)

class DCGANGenerator(nn.Module):
    """
    DCGAN Generator architecture following the guidelines from Radford et al. (1988/2015):
    - Replace any pooling layers with strided convolutions (Discriminator) and fractional-strided convolutions (Generator).
    - Use batch normalization in both the generator and the discriminator.
    - Remove fully connected hidden layers for deeper architectures.
    - Use ReLU activation in generator for all layers except for the output, which uses Tanh.
    - Use LeakyReLU activation in the discriminator for all layers.
    """
    def __init__(self, nz=100, ngf=64, nc=3, image_size=64):
        super(DCGANGenerator, self).__init__()
        # ASSUMED (not in paper): Architecture scaling based on target image size 64x64 following DCGAN architecture guidelines.
        
        # Depending on image size, we scale the number of blocks. For 64x64:
        # Input: (B, nz, 1, 1) -> Output: (B, nc, 64, 64)
        
        self.net = nn.Sequential(
            # Input is Z, going into a convolution
            nn.ConvTranspose2d(nz, ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            # State size: (ngf*8) x 4 x 4
            DCGANGeneratorBlock(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1, use_bn=True),
            
            # State size: (ngf*4) x 8 x 8
            DCGANGeneratorBlock(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, use_bn=True),
            
            # State size: (ngf*2) x 16 x 16
            DCGANGeneratorBlock(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, use_bn=True),
            
            # State size: (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf, nc, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
            # Output state size: (nc) x 64 x 64
        )

    def forward(self, z):
        return self.net(z)


class DCGANDiscriminator(nn.Module):
    """
    DCGAN Discriminator architecture following Radford et al. (2015).
    - Uses LeakyReLU with slope 0.2.
    - Strided convolutions instead of pooling.
    """
    def __init__(self, nc=3, ndf=64, image_size=64):
        super(DCGANDiscriminator, self).__init__()
        # ASSUMED (not in paper): Standard DCGAN discriminator structure for 64x64 images.
        
        self.net = nn.Sequential(
            # Input is (nc) x 64 x 64
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size: (ndf) x 32 x 32
            DCGANDiscriminatorBlock(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, alpha=0.2, use_bn=True),
            
            # State size: (ndf*2) x 16 x 16
            DCGANDiscriminatorBlock(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, alpha=0.2, use_bn=True),
            
            # State size: (ndf*4) x 8 x 8
            DCGANDiscriminatorBlock(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, alpha=0.2, use_bn=True),
            
            # State size: (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid()
            # Output state size: 1 x 1 x 1 (probability of real vs fake)
        )

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)