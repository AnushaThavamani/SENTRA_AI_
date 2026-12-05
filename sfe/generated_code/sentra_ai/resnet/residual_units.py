"""Residual building block units with skip connections."""
import torch
import torch.nn as nn
from conv_blocks import conv3x3, conv1x1

# SPEC: core_method_description = Residual learning building block (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 3)
class ResidualBlock(nn.Module):
    """Standard 2-layer residual block with skip connection F(x) + x."""
    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        # SPEC: 3x3 conv (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                conv1x1(in_planes, planes, stride),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        return self.relu(out)
