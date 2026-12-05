# --- main.py ---
import torch
from model import UNetWithLossWeighting
from train import generate_dummy_dataset, train_model

# SPEC: core_method_description = U-net architecture (example for 32x32 pixels in the lowest resolution). (source: page 2)
# SPEC: core_equations_or_formal_rules = (d) map with a pixel-wise loss weight to force the network to learn the border pixels. (source: page 5)
# SPEC: key_parameters = The x-y-size is provided at the lower left edge of the box. (source: page 2)
# SPEC: training_or_optimization_procedure = There is large consent that successful training of deep net- works requires many thousand annotated training samples. (source: page 1)
# SPEC: dataset_or_example_input = (a) part of an input image of the “PhC-U373” data set. (source: page 7)

# ASSUMED (not in paper): main entrypoint script execution wrapper - standard Python boilerplate to run the training procedure and test shapes.

def main():
    print("Initializing UNetWithLossWeighting entrypoint...")
    
    # Instantiate the model with 1 input channel and 2 classes (segmentation background/foreground)
    n_channels = 1
    n_classes = 2
    model = UNetWithLossWeighting(n_channels=n_channels, n_classes=n_classes, bilinear=False)
    
    # Perform a dummy forward pass to check input/output shapes
    batch_size = 2
    height, width = 256, 256
    dummy_input = torch.randn(batch_size, n_channels, height, width)
    dummy_target = torch.randint(0, n_classes, (batch_size, height, width))
    dummy_weight_map = torch.ones(batch_size, height, width)
    
    print(f"Dummy input shape: {dummy_input.shape}")
    
    logits = model(dummy_input)
    print(f"Dummy output logits shape: {logits.shape}")
    
    loss = model.compute_loss(logits, dummy_target, dummy_weight_map)
    print(f"Computed loss value: {loss.item():.4f}")
    
    print("\nRunning dummy training pipeline as per specifications...")
    train_model()

if __name__ == "__main__":
    main()