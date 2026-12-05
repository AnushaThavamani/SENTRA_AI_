import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -----------------------------------------------------------------------------
# Model Architectures (DCGAN)
# -----------------------------------------------------------------------------
class DCGANGenerator(nn.Module):
    """
    DCGAN Generator architecture.
    Takes a 100-dim uniform noise vector Z and upsamples it via fractional-strided 
    convolutions (ConvTranspose2d) to a 64x64 RGB image.
    Architecture guidelines followed:
    - Replace pooling with fractional-strided convolutions.
    - Use batchnorm in generator (except output layer).
    - Remove fully connected hidden layers.
    - ReLU activation for all layers except output (Tanh).
    """
    def __init__(self, nz=100, ngf=64, nc=3):
        super(DCGANGenerator, self).__init__()
        self.net = nn.Sequential(
            # Input is Z, going into a convolution
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            # State size: (ngf*8) x 4 x 4
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # State size: (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # State size: (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            # State size: (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # Output state size: (nc) x 64 x 64
        )

    def forward(self, input):
        return self.net(input)


class DCGANDiscriminator(nn.Module):
    """
    DCGAN Discriminator architecture.
    Takes a 64x64 RGB image and downsamples it via strided convolutions.
    Architecture guidelines followed:
    - Replace pooling with strided convolutions.
    - Use batchnorm in discriminator (except input layer).
    - Remove fully connected hidden layers (flat output goes to single sigmoid).
    - LeakyReLU activation for all layers (slope = 0.2).
    """
    def __init__(self, nc=3, ndf=64):
        super(DCGANDiscriminator, self).__init__()
        self.net = nn.Sequential(
            # Input is (nc) x 64 x 64 (No batchnorm on input layer)
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size: (ndf) x 32 x 32
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size: (ndf*2) x 16 x 16
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size: (ndf*4) x 8 x 8
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size: (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
            # Output state size: 1 x 1 x 1
        )

    def forward(self, input):
        return self.net(input).view(-1, 1).squeeze(1)


# -----------------------------------------------------------------------------
# Weight Initialization
# -----------------------------------------------------------------------------
def weights_init(m):
    """
    All weights were initialized from a zero-centered Normal distribution with standard deviation 0.02.
    """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


# -----------------------------------------------------------------------------
# Training Script Setup (Runnable with Synthetic/CIFAR data for demo)
# -----------------------------------------------------------------------------
def main():
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters as specified in paper
    batch_size = 128
    image_size = 64
    nz = 100
    ngf = 64
    ndf = 64
    nc = 3
    num_epochs = 2  # Set low for quick runnable demonstration; increase for full training
    lr = 0.0002
    beta1 = 0.5  # Paper explicitly states reducing beta1 to 0.5 helps stabilize training

    # Dataset & DataLoader
    # Using CIFAR-10 resized to 64x64 as a standard runnable proxy for natural image datasets.
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # Scale to [-1, 1] as per paper
    ])

    try:
        dataset = datasets.CIFAR10(root='./data', download=True, transform=transform)
    except Exception:
        print("Dataset download failed. Generating synthetic dataset for code verification.")
        from torch.utils.data import TensorDataset
        synthetic_data = torch.randn(1000, nc, image_size, image_size)
        dataset = TensorDataset(synthetic_data, torch.zeros(1000))

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # Initialize models
    netG = DCGANGenerator(nz=nz, ngf=ngf, nc=nc).to(device)
    netD = DCGANDiscriminator(nc=nc, ndf=ndf).to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    # Loss function and Optimizers
    criterion = nn.BCELoss()

    # Setup Adam optimizers with paper-specified hyperparameters
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader, 0):
            # ---------------------------------------------------------
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            # ---------------------------------------------------------
            netD.zero_grad()
            
            # Train with real
            real_cpu = data[0].to(device)
            batch_size_cur = real_cpu.size(0)
            label = torch.full((batch_size_cur,), 1.0, dtype=torch.float, device=device)
            
            output = netD(real_cpu)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # Train with fake
            noise = torch.randn(batch_size_cur, nz, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(0.0)
            
            output = netD(fake.detach())
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_g_z1 = output.mean().item()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            # ---------------------------------------------------------
            # (2) Update G network: maximize log(D(G(z)))
            # ---------------------------------------------------------
            netG.zero_grad()
            label.fill_(1.0)  # fake labels are real for generator cost
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_g_z2 = output.mean().item()
            
            optimizerG.step()

            if i % 50 == 0:
                print(f'[{epoch}/{num_epochs}] [{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_g_z1:.4f}/{D_g_z2:.4f}')

    print("Training finished successfully!")
    
    # Generate samples to verify output shape
    with torch.no_grad():
        test_noise = torch.randn(16, nz, 1, 1, device=device)
        generated_images = netG(test_noise)
        print(f"Generated sample batch shape: {generated_images.shape}")


if __name__ == '__main__':
    main()