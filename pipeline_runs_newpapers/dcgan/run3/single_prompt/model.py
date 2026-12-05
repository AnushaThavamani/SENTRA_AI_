import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.utils import save_image

# -----------------------------------------------------------------------------
# 1. MODEL ARCHITECTURE (DCGAN)
# -----------------------------------------------------------------------------

class DCGANGenerator(nn.Module):
    """
    DCGAN Generator architecture based on the paper guidelines:
    - No fully connected hidden layers (latent vector Z mapped via linear layer to 4D tensor, then upsampled via ConvTranspose2d).
    - Batch normalization in all layers except the output layer.
    - ReLU activation in all layers except the output layer, which uses Tanh.
    """
    def __init__(self, nz=100, ngf=64, nc=3):
        super(DCGANGenerator, self).__init__()
        # Input is Z, going into a convolution
        self.fc = nn.Linear(nz, ngf * 8 * 4 * 4)
        self.conv1 = nn.Sequential(
            # input is (ngf*8) x 4 x 4
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True)
        )
        self.conv2 = nn.Sequential(
            # state size. (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True)
        )
        self.conv3 = nn.Sequential(
            # state size. (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True)
        )
        self.conv4 = nn.Sequential(
            # state size. (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. (nc) x 64 x 64
        )

    def forward(self, input):
        x = self.fc(input)
        x = x.view(-1, 512, 4, 4)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x


class DCGANDiscriminator(nn.Module):
    """
    DCGAN Discriminator architecture based on the paper guidelines:
    - Replace pooling layers with strided convolutions.
    - Use BatchNorm in all layers except the input layer.
    - Use LeakyReLU activation with slope 0.2 in all layers.
    - No fully connected hidden layers (flattened conv output goes directly to single sigmoid output).
    """
    def __init__(self, nc=3, ndf=64):
        super(DCGANDiscriminator, self).__init__()
        self.conv1 = nn.Sequential(
            # input is (nc) x 64 x 64
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv2 = nn.Sequential(
            # state size. (ndf) x 32 x 32
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv3 = nn.Sequential(
            # state size. (ndf*2) x 16 x 16
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv4 = nn.Sequential(
            # state size. (ndf*4) x 8 x 8
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.fc = nn.Sequential(
            # state size. (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        x = self.conv1(input)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.fc(x)
        return x.view(-1, 1).squeeze(1)


def weights_init(m):
    """
    All weights were initialized from a zero-centered Normal distribution 
    with standard deviation 0.02, as specified in the paper.
    """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


# -----------------------------------------------------------------------------
# 2. SYNTHETIC DATASET FOR RUNNABLE DEMO
# -----------------------------------------------------------------------------

class SyntheticImageDataset(Dataset):
    """
    A dummy dataset to make the project instantly runnable out-of-the-box.
    Generates random 64x64 RGB images scaled in [-1, 1].
    """
    def __init__(self, num_samples=1000):
        self.num_samples = num_samples
        # Random data in [-1, 1] matching Tanh output range
        self.data = torch.randn(num_samples, 3, 64, 64).clamp(-1, 1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx]


# -----------------------------------------------------------------------------
# 3. TRAINING SCRIPT
# -----------------------------------------------------------------------------

def train_dcgan():
    # Specifications from Section 4: Details of Adversarial Training
    batch_size = 128
    nz = 100               # Size of z latent vector
    lr = 0.0002            # Adam learning rate
    beta1 = 0.5            # Adam momentum beta1 (reduced from 0.9 to stabilize training)
    num_epochs = 2         # Set low for quick demo execution
    image_size = 64

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create dataset and dataloader
    dataset = SyntheticImageDataset(num_samples=1024)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # Initialize generator and discriminator
    netG = DCGANGenerator(nz=nz).to(device)
    netD = DCGANDiscriminator().to(device)

    # Apply weight initialization
    netG.apply(weights_init)
    netD.apply(weights_init)

    # Loss function and optimizers
    criterion = nn.BCELoss()

    # Adam optimizer with tuned hyperparameters (lr=0.0002, beta1=0.5)
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    os.makedirs("output_samples", exist_ok=True)
    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader):
            
            # ==========================================
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            # ==========================================
            netD.zero_grad()
            
            # Train with real batch
            real_cpu = data.to(device)
            batch_size_current = real_cpu.size(0)
            label = torch.full((batch_size_current,), 1.0, dtype=torch.float, device=device)
            
            output = netD(real_cpu)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # Train with fake batch
            noise = torch.randn(batch_size_current, nz, device=device)
            fake = netG(noise)
            label.fill_(0.0)
            
            output = netD(fake.detach())
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            # ==========================================
            # (2) Update G network: maximize log(D(G(z)))
            # ==========================================
            netG.zero_grad()
            label.fill_(1.0)  # fake labels are real for generator cost
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            
            optimizerG.step()

            if i % 10 == 0:
                print(f'Epoch [{epoch}/{num_epochs}] Batch [{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

        # Save sample grid after each epoch
        with torch.no_grad():
            # fixed_noise needs to be reshaped to (B, nz) for our fully connected linear entry layer
            noise_flat = fixed_noise.view(-1, nz)
            fake_samples = netG(noise_flat).detach().cpu()
            save_image(fake_samples, f"output_samples/epoch_{epoch}.png", normalize=True, nrow=8)

    print("Training complete! Sample images saved to 'output_samples/' directory.")


if __name__ == "__main__":
    train_dcgan()