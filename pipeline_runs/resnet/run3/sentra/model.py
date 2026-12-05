# --- model.py ---
import torch
import torch.nn as nn
from layers import DCGANGeneratorBlock, DCGANDiscriminatorBlock

class DCGANGenerator(nn.Module):
    """
    DCGAN Generator network as specified in Radford et al. (1511.06434.pdf).
    Maps a latent vector z to an image space.
    """
    def __init__(self, nz=100, ngf=64, nc=3):
        super(DCGANGenerator, self).__init__()
        # SPEC: key_parameters = architecture follows DCGAN guidelines (ngf, nz, nc) (source: page 3)
        # ASSUMED (not in paper): Standard 64x64 output image generation pipeline from noise vector `nz`
        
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
            # State size: (nc) x 64 x 64
        )

    def forward(self, z):
        return self.net(z)


class DCGANDiscriminator(nn.Module):
    """
    DCGAN Discriminator network as specified in Radford et al. (1511.06434.pdf).
    Maps an image to a scalar probability via binary classification.
    """
    def __init__(self, nc=3, ndf=64):
        super(DCGANDiscriminator, self).__init__()
        # SPEC: key_parameters = architecture follows DCGAN guidelines (ndf, nc) (source: page 3)
        # ASSUMED (not in paper): Standard 64x64 input image discrimination pipeline

        self.net = nn.Sequential(
            # Input is (nc) x 64 x 64
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size: (ndf) x 32 x 32
            DCGANDiscriminatorBlock(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, use_bn=True),
            
            # State size: (ndf*2) x 16 x 16
            DCGANDiscriminatorBlock(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, use_bn=True),
            
            # State size: (ndf*4) x 8 x 8
            DCGANDiscriminatorBlock(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, use_bn=True),
            
            # State size: (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid()
            # State size: 1 x 1 x 1
        )

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)