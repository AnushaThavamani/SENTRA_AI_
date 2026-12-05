"""Convolutional primitive blocks for Residual Networks."""
import torch
import torch.nn as nn

# SPEC: 3x3 conv (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution for projection shortcuts."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)
