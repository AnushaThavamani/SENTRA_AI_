import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from model import Transformer

# SPEC: training_or_optimization_procedure = lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5)) (source: Attention.pdf, page 7)
# SPEC: key_parameters = lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5)) (source: Attention.pdf, page 7)
class TransformerScheduler:
    """
    Implements the learning rate schedule described in Attention is All You Need, Eq. 3:
    lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))
    """
    def __init__(self, optimizer: torch.optim.Optimizer, d_model: int, warmup_steps: int = 4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.d_model ** (-0.5) * min(
            self.step_num ** (-0.5),
            self.step_num * (self.warmup_steps ** (-1.5))
        )
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr

def create_masks(src: torch.Tensor, tgt: torch.Tensor, pad_idx: int = 0):
    """
    # ASSUMED (not in paper): Standard padding mask and causal mask creation utility for training batches.
    """
    # src mask: [batch, 1, 1, src_len]
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)

    # tgt mask: combination of padding mask and causal look-ahead mask
    tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
    tgt_len = tgt.size(1)
    tgt_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool()
    tgt_mask = tgt_pad_mask & tgt_causal_mask

    return src_mask, tgt_mask

def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer: torch.optim.Optimizer, 
                scheduler: TransformerScheduler, criterion: nn.Module, device: torch.device):
    """
    # ASSUMED (not in paper): Standard training loop epoch execution with cross-entropy loss.
    """
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        src, tgt = batch
        src = src.to(device)
        tgt = tgt.to(device)

        # Decoder input is shifted right (exclude last token), target output excludes first token
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        # SPEC: dataset_or_example_input = English-to-German translation development set, newstest2013 (source: Attention.pdf, page 9)
        src_mask, tgt_mask = create_masks(src, tgt_input)

        optimizer.zero_grad()
        
        # Forward pass through Transformer model (model outputs linear transformation/logits before softmax)
        # SPEC: core_equations_or_formal_rules = learned linear transformation and softmax function to convert decoder output to predicted next-token probabilities (source: Attention.pdf, page 5)
        output = model(src, tgt_input, src_mask, tgt_mask)

        # Reshape for cross entropy: [batch * seq_len, vocab_size]
        loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
        
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def main():
    # ASSUMED (not in paper): Main function stub demonstrating end-to-end setup and optimization workflow.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Hyperparameters from base model in paper (Attention.pdf, Table 3 / Section 3)
    vocab_size = 32000
    d_model = 512
    num_heads = 8
    num_layers = 6
    d_ff = 2048
    dropout = 0.1
    warmup_steps = 4000

    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        d_ff=d_ff,
        dropout=dropout
    ).to(device)

    # SPEC: training_or_optimization_procedure = Adam optimizer with beta1=0.9, beta2=0.98, eps=1e-9 (source: Attention.pdf, page 7)
    optimizer = Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = TransformerScheduler(optimizer, d_model=d_model, warmup_steps=warmup_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # Dummy dataset stub representing English-to-German translation dataset (newstest2013 / WMT)
    # SPEC: dataset_or_example_input = English-to-German translation development set, newstest2013 (source: Attention.pdf, page 9)
    dummy_src = torch.randint(1, vocab_size, (100, 30))
    dummy_tgt = torch.randint(1, vocab_size, (100, 30))
    dataset = TensorDataset(dummy_src, dummy_tgt)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Run one training epoch as an illustration
    epoch_loss = train_epoch(model, dataloader, optimizer, scheduler, criterion, device)
    print(f"Epoch Loss: {epoch_loss:.4f}")

if __name__ == "__main__":
    main()