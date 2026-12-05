import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ==========================================
# DCGAN ARCHITECTURE SPECIFICATIONS (ICLR 2016)
# ==========================================
# Generator Guidelines:
# - Replace deterministic pooling with fractional-strided convolutions (ConvTranspose2d).
# - Batch Normalization in both generator and discriminator (except output layer of G and input layer of D).
# - Remove fully connected hidden layers; first layer takes noise Z (e.g., 100-dim), 
#   projects and reshapes to a 4-dimensional tensor (e.g., B x 512 x 4 x 4).
# - Use ReLU activation for all layers in Generator except output, which uses Tanh.
# - Spatial upsampling via ConvTranspose2d with stride=2, padding=1.
#
# Discriminator Guidelines:
# - Replace pooling with strided convolutions (Conv2d with stride=2, padding=1).
# - Use LeakyReLU activation (negative slope 0.2).
# - Flatten last convolution layer and feed into a single sigmoid output.

class Generator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3):
        super(Generator, self).__init__()
        # Input: [B, nz, 1, 1] (or project from [B, nz] to [B, ngf*8 * 4 * 4])
        self.init_size = 4
        self.fc = nn.Linear(nz, ngf * 8 * self.init_size * self.init_size)
        
        self.net = nn.Sequential(
            # State: (ngf*8) x 4 x 4
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            # ConvTranspose2d: (in_channels, out_channels, kernel_size, stride, padding)
            # 4 x 4 -> 8 x 8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # 8 x 8 -> 16 x 16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # 16 x 16 -> 32 x 32
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            # 32 x 32 -> 64 x 64 (Assuming 64x64 output for standard DCGAN)
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # Note: Batchnorm is NOT applied to the generator output layer.
        )

    def forward(self, z):
        out = self.fc(z)
        out = out.view(out.shape[0], -1, self.init_size, self.init_size)
        img = self.net(out)
        return img


class Discriminator(nn.Module):
    def __init__(self, nc=3, ndf=64):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            # Input: nc x 64 x 64. Note: Batchnorm is NOT applied to the discriminator input layer.
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 32 x 32
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 16 x 16
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 8 x 8
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 4 x 4 -> 1 x 1 output
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, img):
        out = self.net(img)
        return out.view(-1, 1).squeeze(1)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


def main():
    # ==========================================
    # HYPERPARAMETERS & CONFIGURATION
    # ==========================================
    batch_size = 128
    image_size = 64
    nc = 3          # Number of channels (RGB)
    nz = 100        # Size of z latent vector
    ngf = 64        # Size of feature maps in generator
    ndf = 64        # Size of feature maps in discriminator
    num_epochs = 5  # Set small for runnable script demonstration
    lr = 0.0002
    beta1 = 0.5     # Momentum term Adam as specified in DCGAN paper

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==========================================
    # DATASET & DATALOADER
    # ==========================================
    # Using CIFAR-10 resized to 64x64 as a standard runnable proxy dataset
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    os.makedirs("./data", exist_ok=True)
    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    # ==========================================
    # MODEL INITIALIZATION & OPTIMIZERS
    # ==========================================
    netG = Generator(nz=nz, ngf=ngf, nc=nc).to(device)
    netD = Discriminator(nc=nc, ndf=ndf).to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    # Fixed noise for visual tracking during training
    fixed_noise = torch.randn(64, nz, device=device)

    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader, 0):
            
            # ----------------------------------
            # 1. Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            # ----------------------------------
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
            noise = torch.randn(batch_size_cur, nz, device=device)
            fake = netG(noise)
            label.fill_(0.0)
            
            output = netD(fake.detach())
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            # ----------------------------------
            # 2. Update G network: maximize log(D(G(z)))
            # ----------------------------------
            netG.zero_grad()
            label.fill_(1.0)  # fake labels are real for generator cost
            
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            
            optimizerG.step()

            if i % 100 == 0:
                print(f"Epoch [{epoch}/{num_epochs}] Batch [{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} "
                      f"D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}")

    print("Training finished successfully!")


if __name__ == "__main__":
    main()