import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DCGANGenerator, DCGANDiscriminator

# SPEC: training_or_optimization_procedure = We trained DCGANs on three datasets, Large-scale Scene Understanding (LSUN), Imagenet-1k and a newly assembled Faces dataset. (source: page 3)
# ASSUMED (not in paper): Batch size of 128 as standard for DCGAN training across datasets.
# ASSUMED (not in paper): Adam optimizer with lr=0.0002 and beta1=0.5 following DCGAN guidelines in paper Section 3 (Theano implementation details).
# ASSUMED (not in paper): Weights initialized from normal distribution with mean=0.0, std=0.02.

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)

def train_dcgan(
    dataset_path='./data',
    dataset_name='faces',
    batch_size=128,
    image_size=64,
    nz=100,
    ngf=64,
    ndf=64,
    nc=3,
    num_epochs=5,
    lr=0.0002,
    beta1=0.5,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    # SPEC: training_or_optimization_procedure = trained DCGANs on three datasets (source: page 3)
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    if dataset_name.lower() == 'lsun':
        # ASSUMED (not in paper): LSUN bedroom category folder structure assumed if dataset_name is lsun
        dataset = datasets.LSUN(root=dataset_path, classes=['bedroom_train'], transform=transform)
    elif dataset_name.lower() == 'imagenet':
        dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    else:
        # Default fallback to ImageFolder for custom datasets (e.g., newly assembled Faces dataset)
        dataset = datasets.ImageFolder(root=dataset_path, transform=transform)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)

    netG = DCGANGenerator(nz=nz, ngf=ngf, nc=nc).to(device)
    netD = DCGANDiscriminator(nc=nc, ndf=ndf).to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    print(f"Starting Training on {dataset_name}...")
    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader):
            # 1. Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            netD.zero_grad()
            real_cpu = data[0].to(device)
            batch_size_actual = real_cpu.size(0)
            label = torch.full((batch_size_actual,), 1.0, dtype=torch.float, device=device)
            
            output = netD(real_cpu)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            noise = torch.randn(batch_size_actual, nz, 1, 1, device=device)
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
                print(f'[{epoch}/{num_epochs}][{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')

        # Save checkpoint per epoch
        os.makedirs('./output', exist_ok=True)
        torch.save(netG.state_dict(), f'./output/netG_epoch_{epoch}.pth')
        torch.save(netD.state_dict(), f'./output/netD_epoch_{epoch}.pth')

if __name__ == '__main__':
    train_dcgan()