# --- main.py ---
import torch
import torch.nn as nn

# DEFERRED: Transformer model architecture and embedding components - model.py, layers.py, blocks.py, attention.py
from model import Transformer

def main():
    # SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)
    # ASSUMED (not in paper): Dummy vocabulary size and sequence length for quick verification of forward pass. - Standard practice for transformer sanity checks.
    src_vocab_size = 5000
    tgt_vocab_size = 5000
    d_model = 512
    num_heads = 8
    num_layers = 6
    d_ff = 2048
    dropout = 0.1
    max_len = 100

    # Instantiate the model from model.py
    # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_len=max_len
    )

    # Create dummy input tensors for source and target sequences
    # Batch size: 2, Sequence length: 15
    batch_size = 2
    seq_len = 15
    
    src = torch.randint(0, src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, seq_len))

    print(f"Source input shape: {src.shape}")
    print(f"Target input shape: {tgt.shape}")

    # Run a dummy forward pass
    # SPEC: core_equations_or_formal_rules = We also use the usual learned linear transfor- mation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)

    print(f"Model output shape (predicted logits over vocab): {output.shape}")

    # SPEC: key_parameters & training_or_optimization_procedure = lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) (source: page 7)
    # Demonstration of the learning rate schedule optimizer setup
    warmup_steps = 4000
    step_num = 1000
    lrate = (d_model ** -0.5) * min(step_num ** -0.5, step_num * (warmup_steps ** -1.5))
    print(f"Example calculated learning rate at step {step_num} with {warmup_steps} warmup steps: {lrate:.6f}")

if __name__ == '__main__':
    main()