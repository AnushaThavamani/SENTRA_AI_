import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# SPEC: training_or_optimization_procedure = lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5)) (source: page 7)
# SPEC: key_parameters = We varied the learning rate over the course of training, according to the formula: lrate = d_model^-0.5 * min(step_num^-0.5, step_num * warmup_steps^-1.5) (source: page 7)
class NoamLR:
    """
    Implements the learning rate schedule from "Attention Is All You Need".
    lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))
    """
    def __init__(self, optimizer: optim.Optimizer, d_model: int, warmup_steps: int = 4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.compute_lr(self.step_num)
        for p in self.optimizer.param_groups:
            p['lr'] = lr

    def compute_lr(self, step_num):
        # Prevent division by zero on step 0
        step_num = max(step_num, 1)
        return (self.d_model ** -0.5) * min(step_num ** -0.5, step_num * (self.warmup_steps ** -1.5))


# ASSUMED (not in paper): Dummy dataset generation and training loop structure to provide a complete, runnable train.py module.
def get_train_dataloader(batch_size: int = 32, seq_len: int = 20, vocab_size: int = 32000):
    # SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)
    # DEFERRED: dataset_or_example_input = Full newstest2013 English-to-German translation dataset loading logic - belongs in a data preprocessing pipeline script.
    
    # Using synthetic tensors as a placeholder stub for DataLoader
    src_data = torch.randint(0, vocab_size, (100, seq_len))
    tgt_data = torch.randint(0, vocab_size, (100, seq_len))
    dataset = TensorDataset(src_data, tgt_data)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def train_transformer(model: nn.Module, num_epochs: int = 5, d_model: int = 512, warmup_steps: int = 4000):
    dataloader = get_train_dataloader()
    
    # SPEC: core_equations_or_formal_rules = learned linear transformation and softmax function to convert decoder output to predicted next-token probabilities (source: page 5)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    optimizer = optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    lr_scheduler = NoamLR(optimizer, d_model=d_model, warmup_steps=warmup_steps)

    model.train()
    for epoch in range(num_epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            src, tgt = batch
            
            # tgt_input and tgt_output for teacher forcing setup
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Forward pass through model (assuming model takes src and tgt_input)
            # ASSUMED (not in paper): Standard teacher-forced sequence-to-sequence training interface for Transformer model.
            output = model(src, tgt_input)
            
            # Reshape for cross entropy loss
            loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
            
            loss.backward()
            lr_scheduler.step()
            optimizer.step()
            
        print(f"Epoch {epoch+1}/{num_epochs} completed. Loss: {loss.item():.4f}")