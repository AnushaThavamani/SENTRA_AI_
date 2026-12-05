"""ResNet model architecture implementation."""
import torch
import torch.nn as nn
from residual_units import ResidualBlock
from conv_blocks import conv3x3

# SPEC: 18/34/50/101/152-layers ResNet (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
class ResNet(nn.Module):
    """Deep Residual Network implementation."""
    def __init__(self, block=ResidualBlock, num_blocks=[2, 2, 2, 2], num_classes: int = 10):
        super().__init__()
        self.in_planes = 16
        # SPEC: 3x3 conv, filters = 3 (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
        self.conv1 = conv3x3(3, 16, stride=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(64, num_classes)

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avg_pool(out)
        out = torch.flatten(out, 1)
        return self.linear(out)
