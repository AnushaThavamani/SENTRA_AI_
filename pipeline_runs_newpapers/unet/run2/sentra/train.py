import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model import UNet, WeightedCrossEntropyLoss

# SPEC: training_or_optimization_procedure = There is large consent that successful training of deep networks requires many thousand annotated training samples. (source: page 1)
# SPEC: core_equations_or_formal_rules = map with a pixel-wise loss weight to force the network to learn the border pixels. (source: page 5)

# ASSUMED (not in paper): synthetic dataset generation - using random tensors to provide a runnable complete training loop since dataset files are not part of this task.
# ASSUMED (not in paper): batch size of 1 and standard Adam optimizer - standard practices for U-Net biomedical segmentation when memory is constrained.


def train_model():
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize model
    # SPEC: core_method_description = U-net architecture (example for 32x32 pixels in the lowest resolution). (source: page 2)
    model = UNet(n_channels=1, n_classes=2, bilinear=True).to(device)

    # Initialize loss and optimizer
    criterion = WeightedCrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # ASSUMED (not in paper): Dummy dataset for demonstrating the training procedure with weight maps
    # Inputs: batch_size=2, channels=1, height=572, width=572 (standard U-Net input size)
    # Targets: class indices (0 or 1), height=572, width=572
    # Weight maps: pixel-wise weights to force learning border pixels
    inputs = torch.randn(2, 1, 572, 572)
    targets = torch.randint(0, 2, (2, 572, 572))
    weight_maps = torch.ones(
        2, 572, 572
    )  # Unit weights or heightened at borders per paper

    dataset = TensorDataset(inputs, targets, weight_maps)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    # Training loop
    model.train()
    num_epochs = 2

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch_inputs, batch_targets, batch_weights in dataloader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            batch_weights = batch_weights.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(batch_inputs)

            # Calculate loss using the pixel-wise weight map for borders
            loss = criterion(outputs, batch_targets, weight_map=batch_weights)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(
            f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss / len(dataloader):.4f}"
        )

    # Save trained model weights
    torch.save(model.state_dict(), "unet_biomedical.pth")
    print("Training complete. Model saved to unet_biomedical.pth")


if __name__ == "__main__":
    train_model()