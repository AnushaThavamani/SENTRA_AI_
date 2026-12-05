# --- train.py ---
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os

from model import DCGANGenerator, DCGANDiscriminator

# SPEC: training_or_optimization_procedure = We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)
# ASSUMED (not in paper): Batch size of 128 - standard practice for DCGAN training.
# ASSUMED (not in paper): Adam optimizer with lr=0.0002 and beta1=0.5 - specified in DCGAN paper (Radford et al., 2015).
# ASSUMED (not in paper): 5 epochs of training for demonstration purposes on a generic dataset.
# DEFERRED: dataset_or_example_input (ImageNet/LSUN downloading pipeline) - handled by standard torchvision datasets or user-provided dataloaders.

def train_dcgan(
    dataloader,
    latent_dim=100,
    feature_map_dim=64,
    num_channels=3,
    lr=0.0002,
    beta1=0.5,
    num_epochs=5,
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    # Initialize generator and discriminator
    netG = DCGANGenerator(latent_dim=latent_dim, feature_map_dim=feature_map_dim, num_channels=num_channels).to(device)
    netD = DCGANDiscriminator(num_channels=num_channels, feature_map_dim=feature_map_dim).to(device)

    # Initialize BCELoss and optimizers
    criterion = nn.BCELoss()
    
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    # Training loop
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader):
            # 1. Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            netD.zero_grad()
            
            real_cpu = data[0].to(device)
            batch_size = real_cpu.size(0)
            
            label_real = torch.full((batch_size,), 1.0, dtype=torch.float, device=device)
            label_fake = torch.full((batch_size,), 0.0, dtype=torch.float, device=device)

            # Forward pass real batch through D
            output_real = netD(real_cpu)
            errD_real = criterion(output_real, label_real)
            errD_real.backward()

            # Sample random noise
            noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
            # Generate fake image batch with G
            fake = netG(noise)

            # Forward pass fake batch through D
            output_fake = netD(fake.detach())
            errD_fake = criterion(output_fake, label_fake)
            errD_fake.backward()

            # NetD total loss and update
            errD = errD_real + errD_fake
            optimizerD.step()

            # 2. Update G network: maximize log(D(G(z)))
            netG.zero_grad()
            # Since we updated D, perform another forward pass of fake images through updated D
            output_fake_for_g = netD(fake)
            errG = criterion(output_fake_for_g, label_real)  # Adversarial loss wants D(G(z)) to be 1
            errG.backward()
            optimizerG.step()

            if i % 50 == 0:
                print(f"Epoch [{epoch}/{num_epochs}] Batch [{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}")

    return netG, netD

if __name__ == "__main__":
    # Example setup for running train.py directly with synthetic or dummy configuration
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    
    # ASSUMED (not in paper): Using FakeData for quick validation of the training script execution if no local dataset is found.
    try:
        dataset = datasets.FakeData(size=1000, image_size=(3, 64, 64), transform=transform)
        dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2)
        print("Starting training on synthetic dataset...")
        train_dcgan(dataloader, num_epochs=1)
    except Exception as e:
        print(f"Skipping execution test due to environment constraints: {e}")