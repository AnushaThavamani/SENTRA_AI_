# --- main.py ---
import torch
from model import UNet
from train import train_model

# SPEC: core_method_description = U-net architecture (example for 32x32 pixels in the lowest resolution). (source: page 2)
# SPEC: key_parameters = The x-y-size is provided at the lower left edge of the box. (source: page 2)
# SPEC: dataset_or_example_input = (a) part of an input image of the “PhC-U373” data set. (source: page 7)
# SPEC: training_or_optimization_procedure = There is large consent that successful training of deep net- works requires many thousand annotated training samples. (source: page 1)

# ASSUMED (not in paper): main execution entrypoint - standard boilerplate for running model instantiation, dummy test, and training procedure.

def main():
    print("Initializing U-Net model from model.py...")
    # Instantiate the UNet model for single-channel input and 2 classes (e.g., cell/background)
    net = UNet(n_channels=1, n_classes=2, bilinear=True)
    
    # Create a dummy input tensor matching standard image dimensions (e.g., batch_size=1, channels=1, height=572, width=572 as in original U-Net)
    # SPEC: dataset_or_example_input = (a) part of an input image of the “PhC-U373” data set. (source: page 7)
    dummy_input = torch.randn(1, 1, 572, 572)
    print(f"Dummy input shape: {dummy_input.shape}")

    # Perform a dummy forward pass
    output = net(dummy_input)
    print(f"Dummy output shape: {output.shape}")

    # DEFERRED: training execution - deferred to train.py because train_model is defined there.
    print("Starting training routine from train.py...")
    train_model()

if __name__ == "__main__":
    main()