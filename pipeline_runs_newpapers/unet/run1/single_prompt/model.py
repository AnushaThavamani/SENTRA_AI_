import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2 without padding as specified in the paper"""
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
    def __init__(self, n_channels=1, n_classes=2):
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
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(1024, 512)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(128, 64)

        # Final 1x1 convolution
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

        # Initialize weights according to He et al. (He initialization / Kaiming normal)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                # He initialization: std = sqrt(2 / N) where N = k_h * k_w * c_in
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _crop_and_concat(self, x1, x2):
        """Crop x1 to match the spatial dimensions of x2 and concatenate along channel dim."""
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

        # Expansive path with feature map cropping and concatenation
        x = self.up1(x5)
        x = self._crop_and_concat(x4, x)
        x = self.conv1(x)

        x = self.up2(x)
        x = self._crop_and_canal = self._crop_and_concat(x3, x)
        x = self.conv2(x)

        x = self.up3(x)
        x = self._crop_and_concat(x2, x)
        x = self.conv3(x)

        x = self.up4(x)
        x = self._crop_and_concat(x1, x)
        x = self.conv4(x)

        logits = self.outc(x)
        return logits


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted cross entropy loss as described in the U-Net paper:
    E = sum_{x in Omega} w(x) log(p_l(x)(x))
    Combined with pixel-wise softmax.
    """
    def __init__(self):
        super(WeightedCrossEntropyLoss, self).__init__()

    def forward(self, logits, target, weight_map=None):
        """
        logits: Tensor of shape (N, C, H, W)
        target: Tensor of shape (N, H, W) containing class labels in {0, 1, ..., C-1}
        weight_map: Tensor of shape (N, H, W) containing pixel-wise weights w(x)
        """
        log_p = F.log_softmax(logits, dim=1)
        
        # Gather log probabilities for the true target classes
        # log_p shape: (N, C, H, W), target shape: (N, 1, H, W)
        target_log_p = log_p.gather(1, target.unsqueeze(1)).squeeze(1) # Shape: (N, H, W)

        if weight_map is not None:
            loss = -weighted_sum = torch.sum(weight_map * target_log_p)
            # Normalize by total weight or batch size depending on convention; 
            # standard is often summing over valid region or averaging:
            loss = loss / target.size(0)
        else:
            loss = -torch.mean(target_log_p)

        return loss


if __name__ == "__main__":
    # Verification and testing
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize U-Net for binary/multi-class segmentation (e.g. 2 classes)
    model = UNet(n_channels=1, n_classes=2).to(device)

    # The U-Net paper specifies input tile size such that max-pooling operates on even dimensions.
    # A standard input size yielding a valid output size is e.g. 572x572 -> output 388x388.
    batch_size = 1
    dummy_input = torch.randn(batch_size, 1, 572, 572).to(device)
    dummy_target = torch.randint(0, 2, (batch_size, 388, 388)).to(device)
    dummy_weight = torch.ones((batch_size, 388, 388)).to(device)

    print(f"Input shape: {dummy_input.shape}")
    output = model(dummy_input)
    print(f"Output shape (logits): {output.shape}")

    criterion = WeightedCrossEntropyLoss()
    loss = criterion(output, dummy_target, dummy_weight)
    print(f"Calculated Weighted Cross Entropy Loss: {loss.item():.4f}")

    # Backward pass test
    loss.backward()
    print("Backward pass successful!")