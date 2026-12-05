import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

# Import model architecture if needed (assumed available or mockable)
from model import Transformer

# SPEC: training_or_optimization_procedure = We varied the learning rate over the course of training, according to the formula: lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) (source: page 7)
# SPEC: key_parameters = lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) (source: page 7)
class NoamLR:
    """
    Implements the learning rate schedule described in "Attention Is All You Need", Equation 3.
    Increase the learning rate linearly for the first warmup_steps, and decrease it thereafter
    proportionally to the inverse square root of the step number.
    """
    def __init__(self, optimizer, d_model: int, warmup_steps: int = 4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = lr
        return lr

    def rate(self, step: int = None):
        if step is None:
            step = self.step_num
        # lrate = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
        return (self.d_model ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))


# SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)
# ASSUMED (not in paper): Dummy dataset class - used as a structural placeholder for training execution when actual WMT dataset is not provided.
class DummyTranslationDataset(Dataset):
    def __init__(self, num_samples=100, max_len=50, vocab_size=32000):
        self.num_samples = num_samples
        self.max_len = max_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate random token IDs for source and target sequences
        src = torch.randint(2, self.vocab_size, (self.max_len,))
        tgt = torch.randint(2, self.vocab_size, (self.max_len,))
        return src, tgt


def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss = 0.0

    for batch_idx, (src, tgt) in enumerate(dataloader):
        src = src.to(device)
        tgt = tgt.to(device)

        # Shift target for decoder input and target output
        # tgt_input: up to second-to-last token
        # tgt_output: from second token to end
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        optimizer.zero_grad()

        # Forward pass through Transformer
        # ASSUMED (not in paper): Mask generation logic handled directly inside model forward or inputs
        output = model(src, tgt_input)
        
        # Flatten outputs and targets for cross entropy loss
        # output shape: [batch, seq_len, vocab_size] -> [batch * seq_len, vocab_size]
        vocab_size = output.size(-1)
        loss = criterion(output.contiguous().view(-1, vocab_size), tgt_output.contiguous().view(-1))
        
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Hyperparameters per paper specifications
    d_model = 512
    vocab_size = 32000
    warmup_steps = 4000
    num_epochs = 1
    batch_size = 32

    # Initialize Model (assuming Transformer class is constructed from blocks)
    # DEFERRED: exact instantiation arguments beyond base d_model - handled in model.py
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        num_heads=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        d_ff=2048,
        dropout=0.1
    ).to(device)

    # SPEC: training_or_optimization_procedure = Adam optimizer with beta_1=0.9, beta_2=0.98, epsilon=1e-9 (source: page 7)
    optimizer = Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamLR(optimizer, d_model=d_model, warmup_steps=warmup_steps)

    # Loss function with padding index ignore
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # Dataset stub (representing WMT English-to-German newstest2013 / training sets)
    dataset = DummyTranslationDataset(num_samples=200, max_len=30, vocab_size=vocab_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Training loop demonstration
    for epoch in range(num_epochs):
        avg_loss = train_epoch(model, dataloader, optimizer, scheduler, criterion, device)
        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.4f}")


if __name__ == "__main__":
    main()