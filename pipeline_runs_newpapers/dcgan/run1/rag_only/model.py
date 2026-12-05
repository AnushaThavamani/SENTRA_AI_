import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# -----------------------------------------------------------------------------
# DCGAN Architecture Specifications (from Radford et al., ICLR 2016)
# -----------------------------------------------------------------------------
# Generator:
# 1. Takes uniform noise Z (default 100-dim)
# 2. Fully connected layer to project and reshape to 4-dimensional tensor (e.g., 1024 x 4 x 4)
# 3. Fractional-strided convolutions (ConvTranspose2d) for spatial upsampling.
# 4. Batch Normalization on all layers except the output layer.
# 5. ReLU activation for all hidden layers, Tanh activation for the output layer.
#
# Discriminator:
# 1. Strided convolutions (Conv2d with stride 2) for spatial downsampling.
# 2. Batch Normalization on all layers except the input layer.
# 3. LeakyReLU activation (negative slope 0.2) for all layers.
# 4. Flatten the final convolutional layer into a single sigmoid output.
# -----------------------------------------------------------------------------

class Generator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3):
        super(Generator, self).__init__()
        # Input is Z, going into a convolution
        self.main = nn.Sequential(
            # Input shape: (nz, 1, 1) if using 4x4 base via ConvTranspose2d(nz, ngf * 8, 4, 1, 0)
            # Or fully connected to 4x4 feature map:
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            # State size. (ngf*8) x 4 x 4
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # State size. (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # State size. (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            # State size. (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # Output state size. (nc) x 64 x 64
        )

    def forward(self, input):
        return self.main(input)


class Discriminator(nn.Module):
    def __init__(self, nc=3, ndf=64):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # Input is (nc) x 64 x 64. Note: No batch norm on input layer as per DCGAN guidelines.
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size. (ndf) x 32 x 32
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size. (ndf*2) x 16 x 16
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size. (ndf*4) x 8 x 8
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # State size. (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input).view(-1, 1).squeeze(1)


def weights_init(m):
    """
    Custom weight initialization as described in DCGAN paper:
    All weights initialized from a Normal distribution with mean=0.0, stdev=0.02.
    """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


def train_dcgan():
    # Configuration / Hyperparameters
    image_size = 64
    batch_size = 128
    nz = 100
    ngf = 64
    ndf = 64
    num_epochs = 5  # Set small for runnable demonstration; paper trains much longer
    lr = 0.0002
    beta1 = 0.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data preparation (Using CIFAR-10 resized to 64x64 or dummy data if dataset is absent)
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    try:
        dataset = datasets.CIFAR10(root="./data", download=True, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    except Exception as e:
        print("Could not download dataset, generating synthetic random tensor dataset for pipeline verification.")
        synthetic_data = torch.randn(1000, 3, image_size, image_size)
        synthetic_labels = torch.zeros(1000)
        dataset = torch.utils.data.TensorDataset(synthetic_data, synthetic_labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # Initialize Generator and Discriminator
    netG = Generator(nz=nz, ngf=ngf, nc=3).to(device)
    netG.apply(weights_init)

    netD = Discriminator(nc=3, ndf=ndf).to(device)
    netD.apply(weights_init)

    # Loss function and optimizers (Adam with momentum beta1 = 0.5 as specified)
    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    print(f"Starting Training Loop on device: {device}...")
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader, 0):
            # ---------------------------
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            # ---------------------------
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
            D_z1 = output.mean().item()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            # ---------------------------
            # (2) Update G network: maximize log(D(G(z)))
            # ---------------------------
            netG.zero_grad()
            label.fill_(1.0)  # fake labels are real for generator cost
            
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_z2 = output.mean().item()
            
            optimizerG.step()

            if i % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Batch [{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} "
                      f"D(x): {D_x:.4f} D(G(z)): {D_z1:.4f}/{D_z2:.4f}")

    print("DCGAN training completed successfully.")

if __name__ == "__main__":
    train_dcgan()