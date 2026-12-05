# Guardrail halt audit

The saved new-paper result CSV contains 3 ViT/SENTRA-AI unresolved runs. The records report the terminal state, attempt count, and supported-specification count, but do not record the unresolved requirement field names or the halt reason. No saved run logs were available to recover those details.

The partial original-paper run contains 2 SENTRA-AI records. None of the available records has the same unresolved terminal state. This is limited to the partial Transformer-only rerun and is not evidence about the unrun ResNet or GCN slots.

`guardrail_ablation.csv` records the available facts and explicitly marks unavailable fields. It is an audit of existing evidence, not a new guardrail ablation experiment.
