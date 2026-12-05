import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=2):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Contracting path
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(64, 128)
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(128, 256)
        )
        self.down3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(256, 512)
        )
        self.down4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(512, 1024)
        )

        # Expansive path
        self.up1_conv = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(1024, 512)

        self.up2_conv = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(512, 256)

        self.up3_conv = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(256, 128)

        self.up4_conv = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(128, 64)

        # Final 1x1 convolution
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

        # Weight initialization as described in paper:
        # Gaussian distribution with std = sqrt(2 / N), where N is incoming nodes (fan_in)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                fan_in = m.kernel_size[0] * m.kernel_size[1] * m.in_channels
                std = np.sqrt(2.0 / fan_in)
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def crop_and_concat(self, x1, x2):
        """Crops x1 to match the spatial dimensions of x2 and concatenates along channel axis."""
        diffY = x1.size()[2] - x2.size()[2]
        diffX = x1.size()[3] - x2.size()[3]

        x1_cropped = x1[:, :, diffY // 2 : diffY // 2 + x2.size()[2],
                              diffX // 2 : diffX // 2 + x2.size()[3]]
        return torch.cat([x2, x1_cropped], dim=1)

    def forward(self, x):
        # Contracting path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Expansive path with cropping and concatenation
        u1 = self.up1_conv(x5)
        u1 = self.crop_and_concat(x4, u1)
        u1 = self.conv_up1(u1)

        u2 = self.up2_conv(u1)
        u2 = self.crop_and_concat(x3, u2)
        u2 = self.conv_up2(u2)

        u3 = self.up3_conv(u2)
        u3 = self.crop_and_concat(x2, u3)
        u3 = self.conv_up3(u3)

        u4 = self.up4_conv(u3)
        u4 = self.crop_and_concat(x1, u4)
        u4 = self.conv_up4(u4)

        logits = self.outc(u4)
        return logits


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted cross-entropy loss function as formulated in the U-Net paper:
    E = sum_{x in Omega} w(x) log(p_{l(x)}(x))
    where p_k(x) is the soft-max activation and w(x) is the pre-computed weight map.
    """
    def __init__(self):
        super(WeightedCrossEntropyLoss, self).__init__()

    def forward(self, logits, target, weight_map):
        """
        logits: [B, C, H, W] - raw network outputs
        target: [B, H, W] - ground truth class indices
        weight_map: [B, H, W] - pre-computed weight maps
        """
        # Compute log-probabilities using log_softmax (numerically stable implementation of log(p_k(x)))
        log_probs = F.log_softmax(logits, dim=1)
        
        # Gather the log-probabilities corresponding to the true labels l(x)
        # target shape: [B, H, W] -> unsqueeze(1) -> [B, 1, H, W]
        target_log_probs = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        
        # Apply weight map and compute sum (or mean) over the batch/spatial domain
        loss = -torch.sum(weight_map * target_log_probs)
        return loss


if __name__ == "__main__":
    # Example usage and sanity check for U-Net architecture and weighted loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Instantiate U-Net for 2 classes (e.g. background and cell)
    model = UNet(n_channels=1, n_classes=2).to(device)

    # Standard U-Net input tile size (e.g., 572x572 resulting in valid output spatial dimensions)
    batch_size = 1
    dummy_input = torch.randn(batch_size, 1, 572, 572).to(device)
    
    # Forward pass
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    # Verify Weighted Loss functionality
    criterion = WeightedCrossEntropyLoss()
    # Output spatial dimension after unpadded convolutions in 572x572 input is 388x388
    out_h, out_w = output.shape[2], output.shape[3]
    dummy_target = torch.randint(0, 2, (batch_size, out_h, out_w)).to(device)
    dummy_weight = torch.ones((batch_size, out_h, out_w)).to(device)

    # Crop input tensor or create target matching output dimensions for loss calculation
    # In practice, target patches correspond to the valid output region (388x388)
    loss = criterion(output, dummy_target, dummy_weight)
    print(f"Computed Weighted Loss: {loss.item():.4f}")
    print("U-Net implementation successfully verified!")