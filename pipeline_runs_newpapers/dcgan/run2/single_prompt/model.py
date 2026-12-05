import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# =====================================================================
# DCGAN ARCHITECTURE DEFINITIONS
# =====================================================================

class DCGANGenerator(nn.Module):
    """
    DCGAN Generator architecture.
    Takes a 100-dimensional uniform noise vector Z and upsamples it via
    fractionally-strided convolutions (ConvTranspose2d) to an RGB image.
    
    Architecture guidelines followed:
    - Replace pooling with fractional-strided convolutions.
    - Use batchnorm in generator (except output layer).
    - Use ReLU activation for all layers except output, which uses Tanh.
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
            # State size: (nc) x 64 x 64
        )

    def forward(self, input):
        return self.net(input)


class DCGANDiscriminator(nn.Module):
    """
    DCGAN Discriminator architecture.
    Classifies an RGB image as real or fake using strided convolutions.
    
    Architecture guidelines followed:
    - Replace pooling with strided convolutions.
    - Use batchnorm in discriminator (except input layer).
    - Use LeakyReLU activation for all layers (slope = 0.2).
    - Remove fully connected hidden layers.
    """
    def __init__(self, nc=3, ndf=64):
        super(DCGANDiscriminator, self).__init__()
        self.net = nn.Sequential(
            # Input is (nc) x 64 x 64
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
            # State size: 1 x 1 x 1
        )

    def forward(self, input):
        return self.net(input).view(-1, 1).squeeze(1)


def weights_init(m):
    """
    Custom weight initialization as specified in the paper:
    All weights initialized from a zero-centered Normal distribution with std 0.02.
    """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


# =====================================================================
# TRAINING PIPELINE & RECONSTRUCTION SCRIPT
# =====================================================================

def main():
    # Specifications from Section 4: DETAILS OF ADVERSARIAL TRAINING
    batch_size = 128
    image_size = 64
    nz = 100
    ngf = 64
    ndf = 64
    nc = 3
    num_epochs = 5  # Set small for runnable demonstration; paper trains longer.
    lr = 0.0002
    beta1 = 0.5     # Reduced from 0.9 to prevent training oscillation and instability

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset creation / fallback to dummy data if no real dataset is present
    # The paper uses LSUN, Imagenet-1k, and Faces (no pre-processing besides scaling to [-1, 1])
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    try:
        # Attempt to load CIFAR10 as a readily available proxy dataset for quick verification
        dataset = datasets.CIFAR10(root='./data', download=True, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
        print("Successfully loaded CIFAR-10 dataset.")
    except Exception as e:
        print(f"Could not load real dataset ({e}), creating synthetic random dataset for pipeline demonstration.")
        from torch.utils.data import TensorDataset
        dummy_data = torch.randn(1000, nc, image_size, image_size)
        dataset = TensorDataset(dummy_data, torch.zeros(1000))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # Initialize Generator and Discriminator
    netG = DCGANGenerator(nz=nz, ngf=ngf, nc=nc).to(device)
    netG.apply(weights_init)

    netD = DCGANDiscriminator(nc=nc, ndf=ndf).to(device)
    netD.apply(weights_init)

    # Loss function and Optimizers (Adam optimizer with lr=0.0002, beta1=0.5)
    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    # Fixed noise for inspecting generator progress
    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader, 0):
            ############################################################
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            ############################################################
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
            D_G_z1 = output.mean().item()
            
            errD = errD_real + errD_fake
            optimizerD.step()

            ############################################################
            # (2) Update G network: maximize log(D(G(z)))
            ############################################################
            netG.zero_grad()
            label.fill_(1.0)  # fake labels are real for generator cost
            
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            
            optimizerG.step()

            if i % 50 == 0:
                print(f'Epoch [{epoch}/{num_epochs}] Batch [{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

    print("Training finished successfully. Saving models...")
    os.makedirs('./output', exist_ok=True)
    torch.save(netG.state_dict(), './output/dcgan_generator.pth')
    torch.save(netD.state_dict(), './output/dcgan_discriminator.pth')
    print("Models saved to ./output/")

if __name__ == '__main__':
    main()