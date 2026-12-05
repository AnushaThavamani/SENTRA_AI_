# --- main.py ---
import torch
from model import Transformer

def main():
    # Setup hyperparameters
    src_vocab_size = 5000
    tgt_vocab_size = 5000
    d_model = 512
    num_heads = 8
    num_layers = 6
    d_ff = 2048
    dropout = 0.1
    max_len = 5000

    # Instantiate the model from model.py
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_len=max_len
    )

    # SPEC: dataset_or_example_input = All metrics are on the English-to-German translation development set, newstest2013. (source: page 9)
    # ASSUMED (not in paper): Dummy token tensor input for verification - random token IDs.
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 12

    src = torch.randint(0, src_vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_seq_len))

    # Run a dummy forward pass
    print(f"Input source shape: {src.shape}")
    print(f"Input target shape: {tgt.shape}")

    output = model(src, tgt)

    # SPEC: core_equations_or_formal_rules = We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. (source: page 5)
    print(f"Output prediction shape: {output.shape}")

    # SPEC: key_parameters = We varied the learning rate over the course of training, according to the formula: lrate = d−0.5 model · min(step_num−0.5, step_num · warmup_steps−1.5) (3) (source: page 7)
    # DEFERRED: learning_rate_schedule - Training optimization loop belongs in a separate training/optimization script.

if __name__ == '__main__':
    main()