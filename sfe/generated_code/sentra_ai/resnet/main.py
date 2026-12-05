"""ResNet execution and optimizer builder."""
import torch
import torch.nn as nn
from model import ResNet

def build_resnet_optimizer(model):
    # SPEC: momentum = 0.9 (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
    # SPEC: weight decay = 1e-4 (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
    # SPEC: lr = 0.1 (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
    # SPEC: batch size = 256 (source: Deep_Residual_Learning_for_Image_Recognition.pdf, Page 4)
    return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)

if __name__ == "__main__":
    model = ResNet()
    opt = build_resnet_optimizer(model)
    print(f"ResNet constructed with {sum(p.numel() for p in model.parameters()):,} parameters.")
    dummy_x = torch.randn(2, 3, 32, 32)
    out = model(dummy_x)
    print(f"Forward output shape: {out.shape}")
