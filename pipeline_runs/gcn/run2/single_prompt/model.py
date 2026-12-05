import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2 without padding as specified in U-Net"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, n_classes=2):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes

        # Contracting Path
        self.inc = DoubleConv(in_channels, 64)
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
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

        # Initialize weights following He initialization (Fan-in)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                # He initialization: std = sqrt(2 / N), where N = kernel_width * kernel_height * in_channels
                n = m.kernel_size[0] * m.kernel_size[1] * m.in_channels
                m.weight.data.normal_(0, np.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()

    def _crop(self, tensor, target_tensor):
        """Center crops tensor to match target_tensor spatial dimensions."""
        _, _, h, w = target_tensor.shape
        _, _, th, tw = tensor.shape
        diff_h = (th - h) // 2
        diff_w = (tw - w) // 2
        return tensor[:, :, diff_h:diff_h + h, diff_w:diff_w + w]

    def forward(self, x):
        # Contracting path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Expansive path with feature concatenation and cropping
        x = self.up1_conv(x5)
        x4_cropped = self._crop(x4, x)
        x = torch.cat([x4_cropped, x], dim=1)
        x = self.conv_up1(x)

        x = self.up2_conv(x)
        x3_cropped = self._crop(x3, x)
        x = torch.cat([x3_cropped, x], dim=1)
        x = self.conv_up2(x)

        x = self.up3_conv(x)
        x2_cropped = self._crop(x2, x)
        x = torch.cat([x2_cropped, x], dim=1)
        x = self.conv_up3(x)

        x = self.up4_conv(x)
        x1_cropped = self._crop(x1, x)
        x = torch.cat([x1_cropped, x], dim=1)
        x = self.conv_up4(x)

        logits = self.outc(x)
        return logits


if __name__ == "__main__":
    # Test execution with dummy input matching U-Net paper dimensions
    # For a 572x572 input, valid convolutions result in a 388x388 output segmentation map.
    model = UNet(in_channels=1, n_classes=2)
    model.eval()
    
    dummy_input = torch.randn(1, 1, 572, 572)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    assert output.shape == (1, 2, 388, 388), f"Expected output shape (1, 2, 388, 388), got {output.shape}"
    print("U-Net model successfully instantiated and tested with expected output dimensions!")