import torch
import torch.nn as nn

# Import the Transformer model from model.py
from model import Transformer

def main():
    # Specifications implementation and citations
    # SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)
    # SPEC: key_parameters = lrate = d-0.5 model * min(step_num-0.5, step_num * warmup_steps-1.5) (source: page 7)
    
    # ASSUMED (not in paper): Dummy vocabulary size and sequence length for demonstration - standard sequence-to-sequence test input.
    src_vocab_size = 10000
    tgt_vocab_size = 10000
    d_model = 512
    num_heads = 8
    num_layers = 6
    d_ff = 2048
    max_len = 100
    
    # Instantiate the Transformer model from model.py
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        max_len=max_len,
        dropout=0.1
    )
    
    # Create dummy batch of source and target token ids (batch_size=2, seq_len=20)
    batch_size = 2
    seq_len = 20
    
    src = torch.randint(0, src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, seq_len))
    
    # Forward pass
    output = model(src, tgt)
    
    print("Transformer model successfully instantiated and executed.")
    print(f"Input source shape: {src.shape}")
    print(f"Input target shape: {tgt.shape}")
    print(f"Output logits shape: {output.shape}")
    
    # Verify the learning rate schedule specification can be simulated/tested
    # SPEC: training_or_optimization_procedure = lrate = d-0.5 model * min(step_num-0.5, step_num * warmup_steps-1.5) (source: page 7)
    def lr_lambda(step_num):
        if step_num == 0:
            step_num = 1
        warmup_steps = 4000
        return (d_model ** -0.5) * min(step_num ** -0.5, step_num * (warmup_steps ** -1.5))
    
    sample_lr = lr_lambda(4000)
    print(f"Sample learning rate at step 4000 for d_model={d_model}: {sample_lr:.6f}")

if __name__ == '__main__':
    main()