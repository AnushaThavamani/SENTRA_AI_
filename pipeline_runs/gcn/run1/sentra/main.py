# main.py
import torch
from model import UNet, WeightedCrossEntropyLoss
from train import SyntheticDataset, train_model

# SPEC: core_method_description = U-net architecture (example for 32x32 pixels in the lowest resolution) (source: page 2)
# SPEC: dataset_or_example_input = (a) part of an input image of the “PhC-U373” data set. (source: page 7)
# DEFERRED: train_model implementation - train.py

def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ASSUMED (not in paper): Instantiate model with 1 input channel (grayscale microscopy) and 2 output classes (foreground/background) - standard setup for biomedical segmentation (Ronneberger et al., 2015)
    model = UNet(n_channels=1, n_classes=2, bilinear=True).to(device)

    # Create dummy dataset and dataloader
    # SPEC: training_or_optimization_procedure = successful training of deep networks requires many thousand annotated training samples (source: page 1)
    # ASSUMED (not in paper): Using a small synthetic dataset of 10 samples for a quick runnable verification script - full training would use thousands of real images
    dataset = SyntheticDataset(num_samples=10, height=256, width=256)
    
    # Perform a dummy forward pass to verify model shape output
    dummy_input, dummy_target, dummy_weight = dataset[0]
    dummy_input = dummy_input.unsqueeze(0).to(device)  # Add batch dimension: [1, 1, 256, 256]
    
    print(f"Input shape: {dummy_input.shape}")
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")

    # Verify loss calculation with pixel-wise weight map
    # SPEC: core_equations_or_formal_rules = map with a pixel-wise loss weight to force the network to learn the border pixels (source: page 5)
    criterion = WeightedCrossEntropyLoss()
    target_tensor = dummy_target.unsqueeze(0).to(device)
    weight_tensor = dummy_weight.unsqueeze(0).to(device)
    
    loss = criterion(output, target_tensor, weight_tensor)
    print(f"Initial Weighted Cross Entropy Loss: {loss.item():.4f}")

    # Run quick sanity check training loop
    print("Starting sanity check training run...")
    train_model(
        model=model,
        dataset=dataset,
        epochs=1,
        batch_size=2,
        learning_rate=1e-4,
        device=device
    )
    print("Main execution and verification completed successfully.")

if __name__ == "__main__":
    main()