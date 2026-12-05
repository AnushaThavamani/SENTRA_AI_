import torch
import torch.nn as nn

# Assuming model.py contains a Transformer model or Encoder/Decoder classes.
# Let's import whatever is appropriate for a complete dummy forward pass demonstration.
from model import Encoder, Decoder


# --- SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3) ---
# --- SPEC: core_equations_or_formal_rules = learned linear transformation and softmax function to convert decoder output to predicted next-token probabilities. (source: page 5) ---
# --- SPEC: key_parameters = lrate = d-0.5 model * min(step_num-0.5, step_num * warmup_steps-1.5) (source: page 7) ---
# --- SPEC: training_or_optimization_procedure = increasing learning rate linearly for first warmup_steps, decreasing proportionally to inverse square root of step number. (source: page 7) ---
# --- SPEC: dataset_or_example_input = English-to-German translation development set, newstest2013. (source: page 9) ---

# DEFERRED: Transformer architecture, Encoder, and Decoder definitions - implemented in model.py
# DEFERRED: MultiHeadAttention and ScaledDotProductAttention - implemented in attention.py
# DEFERRED: PositionalEncoding, TransformerEmbedding, PositionwiseFeedForward - implemented in layers.py
# DEFERRED: EncoderBlock, DecoderBlock - implemented in blocks.py


class NoamLR:
    """Implements the learning rate schedule from 'Attention Is All You Need':

    lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))
    """

    def __init__(self, optimizer, d_model: int, warmup_steps: int = 4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.compute_lr()
        for p in self.optimizer.param_groups:
            p["lr"] = lr

    def compute_lr(self):
        # # SPEC: key_parameters = lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (source: page 7)
        step = max(1, self.step_num)
        return (self.d_model ** -0.5) * min(
            step ** -0.5, step * (self.warmup_steps ** -1.5)
        )


class SimpleTransformerDemo(nn.Module):
    """A wrapper combining Encoder and Decoder with a linear projection to vocab

    to simulate the full Transformer sequence-to-sequence model for demonstration.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = Encoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.decoder = Decoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
        )
        # # SPEC: core_equations_or_formal_rules = learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
        self.projection = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        memory = self.encoder(src, mask=src_mask)
        decoder_output = self.decoder(tgt, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        logits = self.projection(decoder_output)
        return logits


if __name__ == "__main__":
    print("Initializing Transformer model for dummy forward pass...")

    # Hyperparameters based loosely on the base model configuration in the paper
    vocab_size = 32000
    d_model = 512
    batch_size = 2
    src_len = 10
    tgt_len = 12

    # Instantiate the model
    model = SimpleTransformerDemo(
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=2,  # Smaller for quick execution in main block
        num_heads=8,
        d_ff=2048,
        dropout=0.1,
    )

    # Create dummy input tensors simulating token IDs (e.g. English source, German target)
    # # SPEC: dataset_or_example_input = English-to-German translation development set, newstest2013. (source: page 9)
    src = torch.randint(0, vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_len))

    # Optimizer and LR scheduler setup
    # # SPEC: training_or_optimization_procedure = lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (source: page 7)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = NoamLR(optimizer, d_model=d_model, warmup_steps=4000)

    # Simulate a training step with the custom scheduler
    lr_scheduler.step()
    print(f"Current learning rate after step 1: {optimizer.param_groups[0]['lr']:.6f}")

    # Forward pass
    model.eval()
    with torch.no_grad():
        output_logits = model(src, tgt)

    print(f"Source input shape: {src.shape}")
    print(f"Target input shape: {tgt.shape}")
    print(f"Output logits shape: {output_logits.shape}")

    # Verify output shape expectations (Batch Size, Target Sequence Length, Vocab Size)
    expected_shape = (batch_size, tgt_len, vocab_size)
    assert (
        output_logits.shape == expected_shape
    ), f"Expected shape {expected_shape}, got {output_logits.shape}"

    print("Dummy forward pass completed successfully!")