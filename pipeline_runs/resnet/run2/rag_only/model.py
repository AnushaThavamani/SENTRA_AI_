import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ==========================================
# DCGAN ARCHITECTURE SPECIFICATIONS (ICLR 2016)
# ==========================================
# 1. Replace any pooling layers with strided convolutions (discriminator) 
#    and fractional-strided convolutions / ConvTranspose2d (generator).
# 2. Use batchnorm in both the generator and the discriminator (except output layer of G, input layer of D).
# 3. Remove fully connected hidden layers for deeper architectures.
# 4. Use ReLU activation in generator for all layers except for the output, which uses Tanh.
# 5. Use LeakyReLU activation in the discriminator for all layers (slope = 0.2).

class Generator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3):
        super(Generator, self).__init__()
        # Input: [B, nz, 1, 1] -> Output: [B, nc, 64, 64]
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
            # State size: (nc) x 64 x 64
        )

    def forward(self, input):
        return self.net(input)


class Discriminator(nn.Module):
    def __init__(self, nc=3, ndf=64):
        super(Discriminator, self).__init__()
        # Input: [B, nc, 64, 64] -> Output: [B, 1]
        self.net = nn.Sequential(
            # Input is (nc) x 64 x 64 (Note: no batchnorm on discriminator input layer)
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
        )

    def forward(self, input):
        return self.net(input).view(-1, 1)


# Weight initialization as specified in DCGAN paper:
# "all weights initialized from a zero-centered Normal distribution with standard deviation 0.02"
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


def train_dcgan(dataset_name="dummy", num_epochs=2, batch_size=64, lr=0.0002, beta1=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset and DataLoader setup
    # For a real run, use datasets.LSUN or datasets.ImageFolder resized to 64x64.
    # Here we create a synthetic dataset if real data isn't present, to ensure script is fully runnable.
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    try:
        # Try loading CIFAR10 as a readily available proxy dataset scaled to 64x64
        dataset = datasets.CIFAR10(root='./data', download=True, transform=transform)
    except Exception:
        # Fallback to random noise tensors if download fails
        print("Dataset download failed/unavailable, using synthetic random tensors for verification.")
        class DummyDataset(torch.utils.data.Dataset):
            def __len__(self): return 512
            def __getitem__(self, idx): return torch.randn(3, 64, 64), 0
        dataset = DummyDataset()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    # Initialize networks
    nz = 100
    netG = Generator(nz=nz).to(device)
    netD = Discriminator().to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    # Loss function and optimizers
    # DCGAN uses Adam optimizer with learning rate 0.0002 and momentum term beta1 0.5
    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader):
            real_images = data[0].to(device)
            current_batch_size = real_images.size(0)

            # ==========================================
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            # ==========================================
            netD.zero_grad()
            
            # Train with real
            label_real = torch.full((current_batch_size, 1), 1.0, device=device)
            output_real = netD(real_images)
            errD_real = criterion(output_real, label_real)
            errD_real.backward()

            # Train with fake
            noise = torch.randn(current_batch_size, nz, 1, 1, device=device)
            fake_images = netG(noise)
            label_fake = torch.full((current_batch_size, 1), 0.0, device=device)
            
            # Detach fake images to avoid gradients flowing back to G during D update
            output_fake = netD(fake_images.detach())
            errD_fake = criterion(output_fake, label_fake)
            errD_fake.backward()

            errD = errD_real + errD_fake
            optimizerD.step()

            # ==========================================
            # (2) Update G network: maximize log(D(G(z)))
            # ==========================================
            netG.zero_grad()
            # Fake labels are real for generator cost
            label_gen = torch.full((current_batch_size, 1), 1.0, device=device)
            output_gen = netD(fake_images)
            errG = criterion(output_gen, label_gen)
            errG.backward()
            optimizerG.step()

            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Batch [{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}")

    print("Training finished successfully.")
    
    # Demonstration of Vector Arithmetic capability mentioned in paper (Section 6.3.2 / Figure 7):
    # Z vectors can be averaged and combined linearly for semantic interpolation/arithmetic.
    with torch.no_grad():
        z1 = torch.randn(1, nz, 1, 1, device=device)
        z2 = torch.randn(1, nz, 1, 1, device=device)
        z_arithmetic = (z1 + z2) / 2.0
        generated_concept = netG(z_arithmetic)
        print("Vector arithmetic sample shape generated successfully:", generated_concept.shape)

if __name__ == "__main__":
    train_dcgan()