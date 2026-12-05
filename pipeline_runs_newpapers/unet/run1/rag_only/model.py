import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(conv => BN => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """
    U-Net architecture as described in Ronneberger et al. (2015).
    Using unpadded convolutions, feature maps crop to match sizes before concatenation.
    """
    def __init__(self, in_channels=1, num_classes=2):
        super(UNet, self).__init__()
        
        # Contracting Path
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2, stride=2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2, stride=2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2, stride=2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2, stride=2), DoubleConv(512, 1024))
        
        # Expansive Path
        self.up1_conv = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(1024, 512)
        
        self.up2_conv = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(512, 256)
        
        self.up3_conv = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(256, 128)
        
        self.up4_conv = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(128, 64)
        
        # Final 1x1 convolution
        self.outc = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # Contracting path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Expansive path with cropping for valid convolution sizing
        # x1, x2, x3, x4 need to be cropped to match the spatial dimensions of the upsampled features.
        
        # up1
        x = self.up1_conv(x5)
        # Crop x4 to match x's shape
        diffY = x4.size()[2] - x.size()[2]
        diffX = x4.size()[3] - x.size()[3]
        x4_crop = x4[:, :, diffY // 2 : diffY // 2 + x.size()[2], diffX // 2 : diffX // 2 + x.size()[3]]
        x = torch.cat([x4_crop, x], dim=1)
        x = self.conv_up1(x)
        
        # up2
        x = self.up2_conv(x)
        diffY = x3.size()[2] - x.size()[2]
        diffX = x3.size()[3] - x.size()[3]
        x3_crop = x3[:, :, diffY // 2 : diffY // 2 + x.size()[2], diffX // 2 : diffX // 2 + x.size()[3]]
        x = torch.cat([x3_crop, x], dim=1)
        x = self.conv_up2(x)
        
        # up3
        x = self.up3_conv(x)
        diffY = x2.size()[2] - x.size()[2]
        diffX = x2.size()[3] - x.size()[3]
        x2_crop = x2[:, :, diffY // 2 : diffY // 2 + x.size()[2], diffX // 2 : diffX // 2 + x.size()[3]]
        x = torch.cat([x2_crop, x], dim=1)
        x = self.conv_up3(x)
        
        # up4
        x = self.up4_conv(x)
        diffY = x1.size()[2] - x.size()[2]
        diffX = x1.size()[3] - x.size()[3]
        x1_crop = x1[:, :, diffY // 2 : diffY // 2 + x.size()[2], diffX // 2 : diffX // 2 + x.size()[3]]
        x = torch.cat([x1_crop, x], dim=1)
        x = self.conv_up4(x)
        
        logits = self.outc(x)
        return logits


def initialize_weights(model):
    """
    Weight initialization described in the paper:
    Draw initial weights from a Gaussian distribution with standard deviation sqrt(2 / N),
    where N is the number of incoming nodes of one neuron.
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            # N = filter_height * filter_width * in_channels
            N = m.weight.shape[1] * m.weight.shape[2] * m.weight.shape[3]
            std = (2.0 / N) ** 0.5
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class WeightedCrossEntropyLoss(nn.Module):
    """
    Implements weighted cross entropy loss:
    E = sum_{x in Omega} w(x) log(p_{l(x)}(x))
    where p_k(x) is the soft-max probability and w(x) is the pre-computed weight map.
    """
    def __init__(self):
        super(WeightedCrossEntropyLoss, self).__init__()

    def forward(self, logits, target, weight_map):
        """
        logits: tensor of shape (B, K, H, W)
        target: tensor of shape (B, H, W) containing class indices {0, 1, ..., K-1}
        weight_map: tensor of shape (B, H, W) containing spatial weight factors
        """
        # Compute log softmax: log(p_k(x))
        log_probs = F.log_softmax(logits, dim=1)
        
        # Gather the log probabilities corresponding to the true target labels
        # target.unsqueeze(1) shape: (B, 1, H, W)
        target_log_probs = log_probs.gather(1, target.unsqueeze(1)).squeeze(1) # shape: (B, H, W)
        
        # Apply the weight map and sum/mean over pixels
        loss = -torch.sum(weight_map * target_log_probs) / target.numel()
        return loss


if __name__ == "__main__":
    # Test the model and loss function with dummy inputs matching paper specifications
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Standard U-Net expects large input tiles to compensate for unpadded border loss
    # e.g., 572x572 input produces 388x388 output segmentation map
    batch_size = 1
    in_channels = 1
    num_classes = 2
    
    model = UNet(in_channels=in_channels, num_classes=num_classes).to(device)
    initialize_weights(model)
    
    criterion = WeightedCrossEntropyLoss()
    
    # Dummy input
    x = torch.randn(batch_size, in_channels, 572, 572).to(device)
    # Target and weight map matching output size (388x388)
    target = torch.randint(0, num_classes, (batch_size, 388, 388)).to(device)
    weight_map = torch.ones((batch_size, 388, 388), dtype=torch.float32).to(device)
    
    # Forward pass
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Compute loss
    loss = criterion(output, target, weight_map)
    print(f"Weighted Cross Entropy Loss: {loss.item():.4f}")
    
    # Backward pass test
    loss.backward()
    print("Backward pass successful!")