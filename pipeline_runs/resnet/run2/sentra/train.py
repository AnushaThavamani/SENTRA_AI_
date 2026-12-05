import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os

from model import DCGANGenerator, DCGANDiscriminator

# SPEC: training_or_optimization_procedure = We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN) (Yu et al., 2015), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)
# DEFERRED: dataset loading for LSUN and Imagenet - dataset setup can be handled via standard torchvision datasets or custom loaders.
# ASSUMED (not in paper): Batch size of 128 as standard for DCGAN training.
# ASSUMED (not in paper): Adam optimizer learning rate of 0.0002 and beta1 of 0.5 as specified in DCGAN paper guidelines.
# ASSUMED (not in paper): Weights initialized from normal distribution with mean 0.0 and std 0.02.

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)

def train_dcgan(
    dataloader: DataLoader,
    nz: int = 100,
    ngf: int = 64,
    ndf: int = 64,
    nc: int = 3,
    image_size: int = 64,
    num_epochs: int = 25,
    lr: float = 0.0002,
    beta1: float = 0.5,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
):
    # Initialize Generator and Discriminator
    netG = DCGANGenerator(nz=nz, ngf=ngf, nc=nc, image_size=image_size).to(device)
    netD = DCGANDiscriminator(nc=nc, ndf=ndf, image_size=image_size).to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    # Setup loss function and optimizers
    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    # Training loop
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader):
            # 1. Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            netD.zero_grad()
            
            # Train with real
            real_cpu = data[0].to(device)
            batch_size = real_cpu.size(0)
            label = torch.full((batch_size,), 1.0, dtype=torch.float, device=device)
            
            output = netD(real_cpu)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # Train with fake
            noise = torch.randn(batch_size, nz, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(0.0)
            
            output = netD(fake.detach())
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            # 2. Update G network: maximize log(D(G(z)))
            netG.zero_grad()
            label.fill_(1.0)  # fake labels are real for generator cost
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            
            optimizerG.step()

            if i % 50 == 0:
                print(f'[{epoch}/{num_epochs}] [{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

    return netG, netD

if __name__ == "__main__":
    # ASSUMED (not in paper): Example execution setup using a dummy dataset or CIFAR-10 if run directly
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    
    # ASSUMED (not in paper): Placeholder dataset initialization for runnable script verification
    dataset = datasets.FakeData(size=1000, image_size=(3, 64, 64), transform=transform)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    netG, netD = train_dcgan(dataloader, num_epochs=2, device=device)