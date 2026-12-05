import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        # Note: Original U-Net does not use BatchNorm, but convolutions are unpadded (valid padding).
        # We use padding=0 to match the valid convolution definition in the paper.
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

        # Contracting Path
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

        # Expansive Path (Up-convolutions and convolutions)
        self.up1_conv = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(1024, 512)

        self.up2_conv = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(512, 256)

        self.up3_conv = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)

        self.up4_conv = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(128, 64)

        # Final 1x1 convolution
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

        # He Initialization (Kaiming normal initialization adapted for ReLU)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                # He initialization: std = sqrt(2 / N)
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def crop_and_concat(self, enc_feat, up_feat):
        """Crops the encoder feature map to match the spatial dimensions of the up-convoluted feature map."""
        _, _, h_up, w_up = up_feat.shape
        _, _, h_enc, w_enc = enc_feat.shape
        
        # Calculate cropping offsets
        dh = (h_enc - h_up) // 2
        dw = (w_enc - w_up) // 2
        
        cropped_enc = enc_feat[:, :, dh:dh + h_up, dw:dw + w_up]
        return torch.cat([cropped_enc, up_feat], dim=1)

    def forward(self, x):
        # Contracting Path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Expansive Path with cropping & concatenation
        u1 = self.up1_conv(x5)
        u1 = self.crop_and_concat(x4, u1)
        u1 = self.conv1(u1)

        u2 = self.up2_conv(u1)
        u2 = self.crop_and_concat(x3, u2)
        u2 = self.conv2(u2)

        u3 = self.up3_conv(u2)
        u3 = self.crop_and_concat(x2, u3)
        u3 = self.conv3(u3)

        u4 = self.up4_conv(u3)
        u4 = self.crop_and_concat(x1, u4)
        u4 = self.conv4(u4)

        logits = self.outc(u4)
        return logits


if __name__ == "__main__":
    # Test project execution with a dummy input
    # The standard input tile size for U-Net (yielding valid convolution output) is 572x572
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = UNet(n_channels=1, n_classes=2).to(device)
    
    # Input size: batch_size=1, channels=1, height=572, width=572
    dummy_input = torch.randn(1, 1, 572, 572).to(device)
    
    output = model(dummy_input)
    print("Input shape:", dummy_input.shape)
    print("Output shape (seamless segmentation map):", output.shape)
    
    # Expected output shape: (1, 2, 388, 388) due to unpadded valid convolutions
    assert output.shape == (1, 2, 388, 388), f"Expected shape (1, 2, 388, 388), got {output.shape}"
    print("U-Net architecture successfully verified!")