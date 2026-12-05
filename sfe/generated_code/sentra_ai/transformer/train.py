"""Training loops, loss calculations, and optimizer setup."""
import torch
import torch.nn as nn
from model import TransformerEncoder

def train_one_epoch(model, optimizer, data_loader, device="cpu"):
    """Executes one epoch of model optimization."""
    model.train()
    criterion = nn.MSELoss()
    total_loss = 0.0
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(data_loader), 1)

def build_optimizer(model, lr: float = 1e-4, beta1: float = 0.9, beta2: float = 0.98, eps: float = 1e-9):
    # SPEC: Adam optimizer with beta1=0.9, beta2=0.98, eps=1e-9 (source: Attention_Is_All_You_Need.pdf, Page 7)
    # ASSUMED (not in paper): base learning rate lr=1e-4
    return torch.optim.Adam(model.parameters(), lr=lr, betas=(beta1, beta2), eps=eps)
