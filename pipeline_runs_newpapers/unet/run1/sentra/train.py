# --- train.py ---
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from model import UNet, WeightedCrossEntropyLoss

# SPEC: training_or_optimization_procedure = There is large consent that successful training of deep networks requires many thousand annotated training samples. (source: page 1)
# SPEC: core_equations_or_formal_rules = map with a pixel-wise loss weight to force the network to learn the border pixels. (source: page 5)

# ASSUMED (not in paper): SyntheticDataset - Created a dummy dataset to make train.py runnable and complete since dataset implementation is not specified in detail.
class SyntheticDataset(Dataset):
    def __init__(self, num_samples=100, height=256, width=256):
        self.num_samples = num_samples
        self.height = height
        self.width = width

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Input image: 1 channel (e.g., phase contrast microscopy)
        image = torch.randn(1, self.height, self.width)
        # Target mask: binary class labels (0 or 1)
        target = torch.randint(0, 2, (self.height, self.width), dtype=torch.long)
        # Weight map for border pixels and balancing
        weight_map = torch.ones((self.height, self.width), dtype=torch.float32)
        return image, target, weight_map

def train_model(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    epochs=5
):
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, (images, targets, weight_maps) in enumerate(dataloader):
            images = images.to(device)
            targets = targets.to(device)
            weight_maps = weight_maps.to(device)

            optimizer.zero_grad()
            
            # Forward pass
            logits = model(images)
            
            # Compute weighted cross entropy loss focusing on border pixels
            loss = criterion(logits, targets, weight_maps)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss / len(dataloader):.4f}")

if __name__ == "__main__":
    # ASSUMED (not in paper): Device selection - using GPU if available else CPU for robust execution.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize U-Net model (n_channels=1 for microscopy images like PhC-U373, n_classes=2 for binary segmentation)
    # SPEC: dataset_or_example_input = (a) part of an input image of the “PhC-U373” data set. (source: page 7)
    model = UNet(n_channels=1, n_classes=2, bilinear=True).to(device)

    # Initialize loss and optimizer
    criterion = WeightedCrossEntropyLoss()
    
    # ASSUMED (not in paper): Optimizer hyperparameters (Adam optimizer with lr=1e-4) - standard robust choice for U-Net training.
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # Create dataset and dataloader
    dataset = SyntheticDataset(num_samples=10, height=256, width=256)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

    # Run training loop
    train_model(model, dataloader, optimizer, criterion, device, epochs=2)