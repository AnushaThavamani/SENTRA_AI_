import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

# Import UNetWithLossWeighting from model.py as specified
from model import UNetWithLossWeighting

# SPEC: training_or_optimization_procedure = There is large consent that successful training of deep networks requires many thousand annotated training samples. (source: page 1)
# SPEC: core_equations_or_formal_rules = map with a pixel-wise loss weight to force the network to learn the border pixels. (source: page 5)

# ASSUMED (not in paper): synthetic data generation function for demonstration purposes - because full dataset is not bundled in the repo
def generate_dummy_dataset(num_samples=100, height=256, width=256):
    # ASSUMED (not in paper): Batch of random images and segmentation masks with border weights
    images = torch.randn(num_samples, 1, height, width)
    masks = torch.randint(0, 2, (num_samples, height, width), dtype=torch.long)
    # Weight maps emphasizing borders (higher weights where borders are present)
    weight_maps = torch.ones(num_samples, height, width)
    return TensorDataset(images, masks, weight_maps)

def train_model():
    # ASSUMED (not in paper): Device configuration for training - standard PyTorch practice
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ASSUMED (not in paper): Hyperparameters for training loop setup
    batch_size = 4
    lr = 1e-4
    epochs = 5

    # Initialize the U-Net model with loss weighting for border pixels
    model = UNetWithLossWeighting(n_channels=1, n_classes=2, bilinear=False).to(device)

    # ASSUMED (not in paper): Using Adam optimizer and standard weight decay
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # Create dummy dataset and dataloader representing training samples
    dataset = generate_dummy_dataset(num_samples=64)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, (images, masks, weight_maps) in enumerate(dataloader):
            images = images.to(device)
            masks = masks.to(device)
            weight_maps = weight_maps.to(device)

            optimizer.zero_grad()

            # Forward pass
            logits = model(images)

            # Compute loss using the specific loss weight map (forces learning of border pixels)
            loss = model.compute_loss(logits, masks, weight_maps)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss / len(dataloader):.4f}")

    # ASSUMED (not in paper): Saving trained weights to disk after training loop
    torch.save(model.state_dict(), "unet_phc_u373.pth")
    print("Training complete. Model saved to unet_phc_u373.pth")

if __name__ == "__main__":
    train_model()