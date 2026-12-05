import math
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# SPEC: training_or_optimization_procedure = We varied the learning rate over the course of training, according to the formula: lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) (source: page 7)
# SPEC: key_parameters = We varied the learning rate over the course of training, according to the formula: lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) (source: page 7)


class TransformerNoamScheduler:
    """Implements the learning rate schedule described in Attention Is All You Need,

    Eq (3): lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))
    """

    def __init__(self, optimizer: optim.Optimizer, d_model: int, warmup_steps: int = 4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.compute_lr(self.step_num)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def compute_lr(self, step_num: int) -> float:
        # SPEC: key_parameters = lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (source: page 7)
        step_num = max(1, step_num)
        return (self.d_model ** -0.5) * min(
            step_num ** -0.5, step_num * (self.warmup_steps ** -1.5)
        )


# SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)
# ASSUMED (not in paper): DummyTranslationDataset - a synthetic dataset stub is provided for completeness since newstest2013 raw data requires external download/tokenization pipelines.


class DummyTranslationDataset(Dataset):
    def __init__(self, num_samples: int = 100, max_len: int = 20, vocab_size: int = 32000):
        # ASSUMED (not in paper): Random integer tensor generation to simulate tokenized parallel corpora (English-to-German)
        self.src = torch.randint(2, vocab_size, (num_samples, max_len))
        self.tgt = torch.randint(2, vocab_size, (num_samples, max_len))

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        return self.src[idx], self.tgt[idx]


def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    """Executes a single training epoch using the Transformer model,

    Adam optimizer, and Noam learning rate schedule.
    """
    model.train()
    total_loss = 0.0

    for src, tgt in dataloader:
        src = src.to(device)
        tgt = tgt.to(device)

        # Decoder inputs and target outputs (shift right by 1 for teacher forcing)
        tgt_input = tgt[:, :-1]
        tgt_y = tgt[:, 1:]

        # Create causal mask for target
        tgt_seq_len = tgt_input.size(1)
        # ASSUMED (not in paper): Standard upper-triangular causal mask implementation for autoregressive decoding
        tgt_mask = (
            torch.triu(torch.ones(tgt_seq_len, tgt_seq_len, device=device)) == 1
        ).transpose(0, 1)
        tgt_mask = tgt_mask.float().masked_fill(tgt_mask == 0, float('-inf')).masked_fill(tgt_mask == 1, float(0.0))

        optimizer.zero_grad()

        # Forward pass through Transformer
        # ASSUMED (not in paper): Assuming model takes (src, tgt_input, src_mask, tgt_mask)
        output = model(src, tgt_input, src_mask=None, tgt_mask=tgt_mask)

        # Compute loss over vocabulary dimensions
        loss = criterion(output.contiguous().view(-1, output.size(-1)), tgt_y.contiguous().view(-1))

        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    # ASSUMED (not in paper): Main routine setting up synthetic training demo for the Transformer architecture.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Hyperparameters from paper base model specifications (source: Table 3 / Section 3)
    d_model = 512
    vocab_size = 32000
    warmup_steps = 4000

    dataset = DummyTranslationDataset(num_samples=64, max_len=30, vocab_size=vocab_size)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    # DEFERRED: model instantiation - instantiated externally or via a top-level train script importing from model.py
    # Here we define the training framework elements: optimizer, scheduler, criterion.
    # ASSUMED (not in paper): Adam optimizer settings (beta_1=0.9, beta_2=0.98, eps=1e-9) as specified in Section 5.3 (Optimizer).
    # We create a dummy model wrapper to allow standalone syntax validation if executed.
    class DummyTransformer(torch.nn.Module):
        def __init__(self, vocab_size, d_model):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab_size, d_model)
            self.fc = torch.nn.Linear(d_model, vocab_size)

        def forward(self, src, tgt, src_mask=None, tgt_mask=None):
            x = self.emb(tgt)
            return self.fc(x)

    model = DummyTransformer(vocab_size, d_model).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = TransformerNoamScheduler(optimizer, d_model=d_model, warmup_steps=warmup_steps)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)

    # Run 1 epoch as a smoke test
    epoch_loss = train_epoch(model, dataloader, optimizer, scheduler, criterion, device)
    print(f'Training completed successfully. Epoch Loss: {epoch_loss:.4f}')


if __name__ == '__main__':
    main()