"""Baseline A: Monolithic Prompting (Ungrounded ResNet implementation)."""
import torch
import torch.nn as nn

class ResNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=10):
        super().__init__()
        # Ungrounded channel and layer guesses
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.conv2(out))
        out = self.pool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)

if __name__ == "__main__":
    m = ResNet()
    x = torch.randn(2, 3, 32, 32)
    print("Baseline A ResNet Output:", m(x).shape)
