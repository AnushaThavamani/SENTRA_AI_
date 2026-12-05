import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. Architecture Implementation (UNet)
# ==========================================

class DoubleConv(nn.Module):
    """
    (conv => ReLU) * 2
    As specified in the paper: unpadded 3x3 convolutions followed by ReLU.
    """
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2):
        super(UNet, self).__init__()
        
        # Contracting Path
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1 = DoubleConv(64, 128)
        self.down2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = DoubleConv(128, 256)
        self.down3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 512)
        self.down4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = DoubleConv(512, 1024)
        
        # Expansive Path
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv5 = DoubleConv(1024, 512)
        
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv6 = DoubleConv(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv7 = DoubleConv(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv8 = DoubleConv(128, 64)
        
        # Final 1x1 Convolution
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)
        
        # Weight initialization as per paper specifications:
        # Gaussian distribution with std = sqrt(2 / N), where N is the number of incoming nodes (fan_in).
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                # fan_in = kernel_size[0] * kernel_size[1] * in_channels
                fan_in = m.weight.data.size(1) * m.weight.data.size(2) * m.weight.data.size(3)
                std = (2.0 / fan_in) ** 0.5
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def crop_and_concat(self, enc_feat, x):
        """
        Crop the contracting path feature map to match the size of the expansive path feature map.
        """
        _, _, h, w = x.shape
        _, _, h_enc, w_enc = enc_feat.shape
        
        # Calculate cropping offsets
        dh = (h_enc - h) // 2
        dw = (w_enc - w) // 2
        
        cropped_enc = enc_feat[:, :, dh:dh + h, dw:dw + w]
        return torch.cat([cropped_enc, x], dim=1)

    def forward(self, x):
        # Contracting Path
        x1 = self.inc(x)
        x2 = self.conv1(self.down1(x1))
        x3 = self.conv2(self.down2(x2))
        x4 = self.conv3(self.down3(x3))
        x5 = self.conv4(self.down4(x4))
        
        # Expansive Path with Skip Connections
        u1 = self.up1(x5)
        x = self.crop_and_concat(x4, u1)
        x = self.conv5(x)
        
        u2 = self.up2(x)
        x = self.crop_and_concat(x3, u2)
        x = self.conv6(x)
        
        u3 = self.up3(x)
        x = self.crop_and_concat(x2, u3)
        x = self.conv7(x)
        
        u4 = self.up4(x)
        x = self.crop_and_concat(x1, u4)
        x = self.conv8(x)
        
        logits = self.outc(x)
        return logits


# ==========================================
# 2. Weighted Cross Entropy Loss
# ==========================================

class WeightedCrossEntropyLoss(nn.Module):
    """
    Implements equation (1) from the paper:
    E = sum_{x in Omega} w(x) * log(p_l(x)(x))
    where p_k(x) is the soft-max probability and w(x) is the pre-computed weight map.
    """
    def __init__(self):
        super(WeightedCrossEntropyLoss, self).__init__()

    def forward(self, logits, target, weight_map):
        """
        logits: [B, C, H, W] raw network activations (before softmax)
        target: [B, H, W] ground truth class indices (integers from 0 to C-1)
        weight_map: [B, H, W] pre-computed pixel-wise weights
        """
        # Compute log-softmax over channels
        log_probs = functional.log_softmax(logits, dim=1)
        
        # Gather log probabilities corresponding to the true target labels
        # log_probs: [B, C, H, W], target: [B, H, W] -> unsqueeze(1) -> [B, 1, H, W]
        target_log_probs = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        
        # Apply pixel-wise weighting and sum/mean over spatial dimensions and batch
        loss = -weight_map * target_log_probs
        return loss.mean()


# ==========================================
# 3. Dummy Dataset for Testing/Verification
# ==========================================

class SyntheticCellDataset(Dataset):
    """
    Synthetic dataset to verify pipeline execution matching input/output expectations.
    UNet input size needs to be large enough to handle 4 max-pooling operations 
    (e.g., 572x572 is the paper's canonical size).
    """
    def __init__(self, num_samples=2, height=572, width=572):
        self.num_samples = num_samples
        self.height = height
        self.width = width

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Input image: [1, H, W]
        image = torch.randn(1, self.height, self.width)
        
        # Output unpadded size calculation:
        # 572 -> 570 -> 568 (conv1) -> pool (284) -> conv (282, 280) -> pool (140) ...
        # Standard valid convolution output for 572x572 input is 388x388.
        # Let's determine output spatial dimensions:
        # A convenient way is to run a dummy forward pass or compute statically.
        # For 572x572 input, valid output size is 388x388.
        target_h, target_w = 388, 388
        
        target = torch.randint(0, 2, (target_h, target_w), dtype=torch.long)
        weight_map = torch.ones((target_h, target_w), dtype=torch.float32)
        
        return image, target, weight_map


# ==========================================
# 4. Runnable Verification Script
# ==========================================

if __name__ == "__main__":
    print("Initializing U-Net model and verifying architecture...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Instantiate model
    model = UNet(in_channels=1, out_channels=2).to(device)
    
    # Setup dataset and dataloader (batch_size=1 as specified in the paper)
    dataset = SyntheticCellDataset(num_samples=2, height=572, width=572)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    # Setup optimizer with momentum = 0.99 as specified in the paper
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.99)
    criterion = WeightedCrossEntropyLoss()
    
    model.train()
    for epoch in range(1):
        for batch_idx, (images, targets, weight_maps) in enumerate(dataloader):
            images = images.to(device)
            targets = targets.to(device)
            weight_maps = weight_maps.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images)
            print(f"Input shape: {images.shape}")
            print(f"Output logits shape: {outputs.shape}")
            
            # Compute loss
            loss = criterion(outputs, targets, weight_maps)
            print(f"Computed Weighted Cross Entropy Loss: {loss.item():.4f}")
            
            # Backward pass & Optimization step
            loss.backward()
            optimizer.step()
            print("Optimization step completed successfully.")

    print("U-Net implementation verification completed successfully.")