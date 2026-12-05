import torch
import torch.nn as nn
from layers import DCGANDiscriminatorBlock, DCGANGeneratorBlock

# SPEC: core_method_description = Evidence found in 1511.06434.pdf, page 2: (Zeiler & Fergus, 2014) showed that by using deconvolutions and filtering the maximal activations, one can find the approximate purpose of each convolution filter in the network. (source: page 2)
# SPEC: training_or_optimization_procedure = Evidence found in 1511.06434.pdf, page 3: 4 DETAILS OF ADVERSARIAL TRAINING We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN) (Yu et al., 2015), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)
# SPEC: key_parameters = Evidence found in 1511.06434.pdf, page 6: for all hyperparameter and model selection. (source: page 6)

class DCGANGenerator(nn.Module):
    """
    DCGAN Generator architecture following Section 3 (The Architecture of the Adversarial Network) 
    guidelines from Radford et al. (1511.06434).
    """
    def __init__(self, latent_dim=100, feature_map_dim=64, num_channels=3):
        super(DCGANGenerator, self).__init__()
        
        # ASSUMED (not in paper): Standard architectural scaling for 64x64 output starting from 100-dim noise vector.
        # Architecture guidelines from paper:
        # - Replace any pooling layers with strided convolutions (discriminator) and fractional-strided convolutions (generator).
        # - Use batch normalization in both the generator and the discriminator.
        # - Remove fully connected hidden layers for deeper architectures.
        # - Use ReLU activation in generator for all layers except for the output, which uses Tanh.
        # - Use LeakyReLU activation in the discriminator for all layers.
        
        self.latent_dim = latent_dim
        
        # Initial projection and reshaping (from latent_dim to 4x4 spatial feature map)
        # Assuming 64x64 output image resolution as standard in DCGAN paper experiments.
        self.init_block = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, feature_map_dim * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(feature_map_dim * 8),
            nn.ReLU(inplace=True)
        )
        
        # Using DCGANGeneratorBlock from layers.py
        # 4x4 -> 8x8
        self.block1 = DCGANGeneratorBlock(feature_map_dim * 8, feature_map_dim * 4, kernel_size=4, stride=2, padding=1, use_bn=True)
        # 8x8 -> 16x16
        self.block2 = DCGANGeneratorBlock(feature_map_dim * 4, feature_map_dim * 2, kernel_size=4, stride=2, padding=1, use_bn=True)
        # 16x16 -> 32x32
        self.block3 = DCGANGeneratorBlock(feature_map_dim * 2, feature_map_dim, kernel_size=4, stride=2, padding=1, use_bn=True)
        
        # Final output block: 32x32 -> 64x64
        self.final_block = nn.Sequential(
            nn.ConvTranspose2d(feature_map_dim, num_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
            # SPEC: core_equations_or_formal_rules = Evidence found in 1511.06434.pdf, page 7: We also do not use log-likelihood metrics to quantitatively assess the model, as it is a poor metric. (source: page 7)
        )

    def forward(self, z):
        # z shape: (batch_size, latent_dim, 1, 1) or (batch_size, latent_dim)
        if z.dim() == 2:
            z = z.unsqueeze(-1).unsqueeze(-1)
        
        out = self.init_block(z)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.final_block(out)
        return out


class DCGANDiscriminator(nn.Module):
    """
    DCGAN Discriminator architecture following Section 3 guidelines from Radford et al. (1511.06434).
    """
    def __init__(self, num_channels=3, feature_map_dim=64):
        super(DCGANDiscriminator, self).__init__()
        
        # ASSUMED (not in paper): Standard architectural scaling for 64x64 input image processing.
        # Architecture guidelines from paper:
        # - Use LeakyReLU activation in the discriminator for all layers (slope=0.2 in layers.py).
        # - Downsample with strided convolutions.
        # - Batch normalization applied to all layers except input conv and output sigmoid.
        
        # Initial block: 64x64 -> 32x32 (no batch norm per DCGAN guidelines)
        self.init_block = nn.Sequential(
            nn.Conv2d(num_channels, feature_map_dim, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Using DCGANDiscriminatorBlock from layers.py
        # 32x32 -> 16x16
        self.block1 = DCGANDiscriminatorBlock(feature_map_dim, feature_map_dim * 2, kernel_size=4, stride=2, padding=1, use_bn=True, slope=0.2)
        # 16x16 -> 8x8
        self.block2 = DCGANDiscriminatorBlock(feature_map_dim * 2, feature_map_dim * 4, kernel_size=4, stride=2, padding=1, use_bn=True, slope=0.2)
        # 8x8 -> 4x4
        self.block3 = DCGANDiscriminatorBlock(feature_map_dim * 4, feature_map_dim * 8, kernel_size=4, stride=2, padding=1, use_bn=True, slope=0.2)
        
        # Final classification block: 4x4 -> 1x1
        self.final_block = nn.Sequential(
            nn.Conv2d(feature_map_dim * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.init_block(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.final_block(out)
        
        # Flatten to (batch_size, 1)
        return out.view(out.size(0), -1)