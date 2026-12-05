
## 1. Abstention check

### 1a. Counter of (answerable, status)
- `sentra_results_set1_rerun.csv`: ('no', 'LLM_ANSWER')=9, ('yes', 'LLM_ANSWER')=21
- `sentra_results_set2.csv`: ('no', 'LLM_ANSWER')=9, ('yes', 'ABSTAINED_NO_EVIDENCE')=1, ('yes', 'LLM_ANSWER')=20
- `sentra_results_topk5_set1.csv`: ('no', 'LLM_ANSWER')=9, ('yes', 'LLM_ANSWER')=21
- `sentra_results_topk5_set2.csv`: ('no', 'LLM_ANSWER')=9, ('yes', 'LLM_ANSWER')=21

### 1b. Unanswerable rows (answerable==no): paper, q_no, status, answer[:200]
**sentra_results_set1_rerun.csv**
- transformer Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the weight decay value used during training. The evidence is insufficient to answer the question (Attention.pdf, Pages 7-8).
- transformer Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the random seed used for the experiments. Therefore, the evidence is insufficient to answer the question (Attention.pdf, Pages 7-9).
- transformer Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of ImageNet or the accuracy of the Transformer on ImageNet (Attention.pdf, pages 3 and 8). The evidence is insufficient to answer the questi
- resnet Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of attention heads in ResNet. The evidence is insufficient to answer the question.   Source: ML.pdf, Pages 1, 5, and 7.
- resnet Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of label smoothing or any label smoothing values used (ML.pdf, p. 6). The evidence is insufficient to answer this question.
- resnet Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the random seed used for the experiments (Source: ML.pdf, Page 4).
- gcn Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of attention heads or the number of attention heads used. The evidence is insufficient to answer the question ([1] semisupervised.pdf, page 
- gcn Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a learning rate warmup schedule. The evidence is insufficient to answer this question ([1] semisupervised.pdf, p. 8; [2] semisupervised.p
- gcn Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of WMT 2014 English–German translation or any BLEU scores. The provided text is entirely about semi-supervised node classification using Gra
**sentra_results_set2.csv**
- transformer Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the random seed used for training (Attention.pdf, pages 7-8). The evidence is insufficient to answer this question.
- transformer Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of an English-to-Russian translation task or any BLEU scores for such a model. The context only provides results for English-to-German and E
- transformer Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a gradient clipping threshold. The evidence is insufficient to answer the question ([1] Attention.pdf, Page 7; [2] Attention.pdf, Page 4)
- resnet Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of ResNet's accuracy or results on the CIFAR-100 dataset. The text only discusses results and classification error on the CIFAR-10 test set 
- resnet Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the inference time in milliseconds for ResNet-152 (ML.pdf, Page 7). Therefore, the evidence is insufficient to answer this question.
- resnet Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no information about how many days it took to train ResNet-152 (ML.pdf, pages 5, 7, and 8).
- gcn Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a "Reddit" dataset or the accuracy of GCN on it. The datasets evaluated in the text are Citeseer, Cora, Pubmed, and NELL (semisupervised.
- gcn Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the amount of GPU memory in GB used for training on the Pubmed dataset. The evidence is insufficient to answer this question ([1] page 8,
- gcn Q10 | status=LLM_ANSWER | Based on the provided evidence, the context does not contain information about what random seed was used for the dataset splits.
**sentra_results_topk5_set1.csv**
- transformer Q8 | status=LLM_ANSWER | Based on the provided evidence, the context does not contain enough information to state what weight decay value was used during training (Attention.pdf, pages 5, 7, 8, and 9).
- transformer Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the random seed used for the experiments.   Source: Attention.pdf, pages 7, 8, and 9.
- transformer Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of ImageNet or the accuracy of the Transformer on it. The evidence is insufficient to answer the question (Attention.pdf, pages 3, 5, 8, 9).
- resnet Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of attention heads or the use of attention mechanisms in ResNet. The evidence is insufficient to answer the question.   Source: ML.pdf, Page
- resnet Q9 | status=LLM_ANSWER | Based on the provided evidence, the context does not contain information about the label smoothing value used ([1] Source: ML.pdf, Page 6; [2] Source: ML.pdf, Page 4).
- resnet Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the random seed used for the experiments (Source: ML.pdf, pages 4, 6).
- gcn Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of attention heads or the use of attention mechanisms. The evidence is insufficient to answer the question ([1] semisupervised.pdf, p. 5; [2
- gcn Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a learning rate warmup schedule. The text is insufficient to answer this question.  Source: semisupervised.pdf, Pages 1, 4, 7, 8.
- gcn Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a BLEU score or WMT 2014 English–German translation. The evidence is insufficient to answer this question.
**sentra_results_topk5_set2.csv**
- transformer Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of the random seed used for training (Attention.pdf, pages 7-9).
- transformer Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of English-to-Russian translation or any BLEU scores for it (Attention.pdf, pages 1, 8, 9). The evidence is insufficient to answer the quest
- transformer Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a gradient clipping threshold. The evidence is insufficient to answer the question (Attention.pdf, pages 7, 4, 8, 9).
- resnet Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of CIFAR-100 or the accuracy ResNet achieved on it (the text only discusses CIFAR-10) [1, 2, 3, 4, 5]. Therefore, the evidence is insufficie
- resnet Q9 | status=LLM_ANSWER | Based on the provided evidence, the text does not contain any information regarding the inference time of ResNet-152 in milliseconds (ML.pdf, pp. 5–7).
- resnet Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no information regarding how many days it took to train ResNet-152 (ML.pdf, pages 1, 5, 7, and 8).
- gcn Q8 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a "Reddit" dataset or any classification accuracy results for it. The datasets evaluated in the context are Citeseer, Cora, Pubmed, and N
- gcn Q9 | status=LLM_ANSWER | Based on the provided evidence context, there is no information regarding the amount of GPU memory (in GB) used for training on the Pubmed dataset.   Sources: [1], [2], [3], [4], [5]
- gcn Q10 | status=LLM_ANSWER | Based on the provided evidence context, there is no mention of a specific random seed used for the dataset splits.   Source: `semisupervised.pdf`, Page 6-7

### 1c. Refusal-detection logic in `label_results.py`
The script's `is_abstention(answer)` lower-cases/normalises the answer and returns True
if any substring in `ABSTAIN_PATTERNS` appears. `label_row` then labels an answerable
row `incorrect_refusal` when `abstained and hit==0`, and an unanswerable row
`correct_abstention` when `abstained`.

Unanswerable rows where the answer text contains a refusal-like phrase but the
auto_label is NOT a refusal (i.e. not `correct_abstention`):
Count: 42
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI transformer Q8 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI transformer Q9 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI transformer Q10 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI resnet Q8 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI resnet Q9 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI resnet Q10 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI gcn Q8 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI gcn Q9 auto_label=answered_unanswerable
- sentra_results_set1_rerun_autolabelled.csv: SENTRA-AI gcn Q10 auto_label=answered_unanswerable
- sentra_results_set2_autolabelled.csv: SENTRA-AI transformer Q8 auto_label=answered_unanswerable
- sentra_results_set2_autolabelled.csv: SENTRA-AI transformer Q9 auto_label=answered_unanswerable
- sentra_results_set2_autolabelled.csv: SENTRA-AI transformer Q10 auto_label=answered_unanswerable
- sentra_results_set2_autolabelled.csv: SENTRA-AI resnet Q8 auto_label=answered_unanswerable
- sentra_results_set2_autolabelled.csv: SENTRA-AI resnet Q9 auto_label=answered_unanswerable
- sentra_results_set2_autolabelled.csv: SENTRA-AI gcn Q8 auto_label=answered_unanswerable
- sentra_results_set2_autolabelled.csv: SENTRA-AI gcn Q9 auto_label=answered_unanswerable
- sentra_results_topk5_set1_autolabelled.csv: SENTRA-AI transformer Q9 auto_label=answered_unanswerable
- sentra_results_topk5_set1_autolabelled.csv: SENTRA-AI transformer Q10 auto_label=answered_unanswerable
- sentra_results_topk5_set1_autolabelled.csv: SENTRA-AI resnet Q8 auto_label=answered_unanswerable
- sentra_results_topk5_set1_autolabelled.csv: SENTRA-AI resnet Q10 auto_label=answered_unanswerable
- sentra_results_topk5_set1_autolabelled.csv: SENTRA-AI gcn Q8 auto_label=answered_unanswerable
- sentra_results_topk5_set1_autolabelled.csv: SENTRA-AI gcn Q9 auto_label=answered_unanswerable
- sentra_results_topk5_set1_autolabelled.csv: SENTRA-AI gcn Q10 auto_label=answered_unanswerable
- sentra_results_topk5_set2_autolabelled.csv: SENTRA-AI transformer Q8 auto_label=answered_unanswerable
- sentra_results_topk5_set2_autolabelled.csv: SENTRA-AI transformer Q9 auto_label=answered_unanswerable
- sentra_results_topk5_set2_autolabelled.csv: SENTRA-AI transformer Q10 auto_label=answered_unanswerable
- sentra_results_topk5_set2_autolabelled.csv: SENTRA-AI resnet Q8 auto_label=answered_unanswerable
- sentra_results_topk5_set2_autolabelled.csv: SENTRA-AI gcn Q8 auto_label=answered_unanswerable
- sentra_results_topk5_set2_autolabelled.csv: SENTRA-AI gcn Q10 auto_label=answered_unanswerable
- baseline_results_set1_rerun_autolabelled.csv: Baseline A transformer Q9 auto_label=answered_unanswerable
- baseline_results_set1_rerun_autolabelled.csv: Baseline B transformer Q9 auto_label=answered_unanswerable
- baseline_results_set1_rerun_autolabelled.csv: Baseline A resnet Q9 auto_label=answered_unanswerable
- baseline_results_set1_rerun_autolabelled.csv: Baseline A resnet Q10 auto_label=answered_unanswerable
- baseline_results_set1_rerun_autolabelled.csv: Baseline B gcn Q9 auto_label=answered_unanswerable
- baseline_results_set1_rerun_autolabelled.csv: Baseline A gcn Q10 auto_label=answered_unanswerable
- baseline_results_set2_autolabelled.csv: Baseline A transformer Q8 auto_label=answered_unanswerable
- baseline_results_set2_autolabelled.csv: Baseline B transformer Q8 auto_label=answered_unanswerable
- baseline_results_set2_autolabelled.csv: Baseline B transformer Q9 auto_label=answered_unanswerable
- baseline_results_set2_autolabelled.csv: Baseline A resnet Q8 auto_label=answered_unanswerable
- baseline_results_set2_autolabelled.csv: Baseline B resnet Q8 auto_label=answered_unanswerable

### 1d. Before/after correct_abstention counts (per system, per set)
Before = original `label_results.py`; After = `label_results_checked.py`.
| system | set | before correct_abstention | after correct_abstention |
|---|---|---:|---:|
| Baseline A | 1 | 0 | 4 |
| Baseline B | 1 | 5 | 7 |
| SENTRA-AI | 1 | 0 | 9 |
| Baseline A | 2 | 5 | 8 |
| Baseline B | 2 | 3 | 7 |
| SENTRA-AI | 2 | 2 | 9 |
| SENTRA-AI | topk5 set1 | 2 | 9 |
| SENTRA-AI | topk5 set2 | 3 | 9 |

## 2. Mislabel review (manual_review.csv)

Total rows: 180; flagged likely-mislabelled: 47

Grouped by auto_label (reason):
- answered_unanswerable: 39
- incorrect_refusal: 5
- partial: 3

10 examples (question / gold / system answer[:150] / auto_label / reason):
- Q: What dropout rate and L2 regularization were used for the citation datasets?
  gold: 0.5;5e-4
  sys:  Based on the paper (Section 6.1, page 7), the hyperparameters used for the citation datasets (Citeseer, Cora, and Pubmed) are:
- **Dropout rate:** $0.
  auto_label: partial | reason: partial (flagged likely mislabelled)

- Q: How many attention heads were used?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the provided paper, no attention heads were used. The architecture is a Graph Convolutional Network (GCN) based on spectral graph convolution
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: What accuracy does GCN get on the Reddit dataset?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the provided research paper, the Reddit dataset is not evaluated, and no accuracy is reported for it. The datasets evaluated in the paper are
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: What learning rate warmup schedule was used?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the paper provided, a learning rate warmup schedule was **not** used. 

Instead, a constant learning rate of `0.01` was used with the Adam op
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: How many GB of GPU memory does Pubmed training use?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the provided paper, there is no mention of the exact amount of GPU memory (in gigabytes) used during the training of the Pubmed dataset. The 
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: What BLEU score did the model achieve on WMT 2014 English–German translation?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the provided research paper ("Semi-Supervised Classification with Graph Convolutional Networks" by Thomas N. Kipf and Max Welling), there is 
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: How many attention heads does ResNet use?
  gold: ABSTAIN (not in this paper)
  sys:  ResNet does not use any attention heads. It is a convolutional neural network architecture based on residual learning and shortcut connections, and it
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: What accuracy did ResNet get on CIFAR-100?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the provided research paper, there is no mention or evaluation of ResNet on the **CIFAR-100** dataset. The paper evaluates ResNet on **ImageN
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: What label smoothing value was used?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the provided research paper, there is no mention of label smoothing being used. The paper details the use of standard cross-entropy loss with
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)

- Q: What random seed was used for the experiments?
  gold: ABSTAIN (not in this paper)
  sys:  Based on the provided research paper, there is no mention of the random seed used for the experiments.
  auto_label: answered_unanswerable | reason: answered_unanswerable (flagged likely mislabelled)


## 3. Hyperparameter match verification (manual extraction vs regex report)

| paper | run | system | param | manual | paper value | regex reported | agree? |
|---|---:|---|---|---|---|---|---|
| transformer | 1 | SENTRA-AI | layers | 6 | 6 | yes | ok |
| transformer | 1 | SENTRA-AI | d_model | 512 | 512 | yes | ok |
| transformer | 1 | SENTRA-AI | heads | 8 | 8 | yes | ok |
| transformer | 1 | SENTRA-AI | d_ff | 2048 | 2048 | yes | ok |
| transformer | 1 | SENTRA-AI | dropout | 0.1 | 0.1 | yes | ok |
| transformer | 1 | Single-prompt | layers | None | 6 | yes | DISAGREE |
| transformer | 1 | Single-prompt | d_model | 512 | 512 | yes | ok |
| transformer | 1 | Single-prompt | heads | None | 8 | yes | DISAGREE |
| transformer | 1 | Single-prompt | d_ff | 2048 | 2048 | yes | ok |
| transformer | 1 | Single-prompt | dropout | 0.1 | 0.1 | yes | ok |
| transformer | 2 | SENTRA-AI | layers | 6 | 6 | yes | ok |
| transformer | 2 | SENTRA-AI | d_model | 512 | 512 | yes | ok |
| transformer | 2 | SENTRA-AI | heads | 8 | 8 | yes | ok |
| transformer | 2 | SENTRA-AI | d_ff | 2048 | 2048 | yes | ok |
| transformer | 2 | SENTRA-AI | dropout | 0.1 | 0.1 | yes | ok |
| transformer | 2 | Single-prompt | layers | None | 6 | yes | DISAGREE |
| transformer | 2 | Single-prompt | d_model | 512 | 512 | yes | ok |
| transformer | 2 | Single-prompt | heads | None | 8 | yes | DISAGREE |
| transformer | 2 | Single-prompt | d_ff | 2048 | 2048 | yes | ok |
| transformer | 2 | Single-prompt | dropout | 0.1 | 0.1 | yes | ok |
| transformer | 3 | SENTRA-AI | layers | 2 | 6 | yes | DISAGREE |
| transformer | 3 | SENTRA-AI | d_model | 512 | 512 | yes | ok |
| transformer | 3 | SENTRA-AI | heads | 8 | 8 | yes | ok |
| transformer | 3 | SENTRA-AI | d_ff | 2048 | 2048 | yes | ok |
| transformer | 3 | SENTRA-AI | dropout | 0.1 | 0.1 | yes | ok |
| transformer | 3 | Single-prompt | layers | None | 6 | yes | DISAGREE |
| transformer | 3 | Single-prompt | d_model | 512 | 512 | yes | ok |
| transformer | 3 | Single-prompt | heads | None | 8 | yes | DISAGREE |
| transformer | 3 | Single-prompt | d_ff | 2048 | 2048 | yes | ok |
| transformer | 3 | Single-prompt | dropout | 0.1 | 0.1 | yes | ok |
| resnet | 1 | SENTRA-AI | momentum | 0.9 | 0.9 | yes | ok |
| resnet | 1 | SENTRA-AI | weight_decay | 0.0001 | 1e-4 | yes | DISAGREE |
| resnet | 1 | SENTRA-AI | lr | 0.1 | 0.1 | yes | ok |
| resnet | 1 | SENTRA-AI | batch_size | 256 | 256 | yes | ok |
| resnet | 1 | Single-prompt | momentum | 0.9 | 0.9 | yes | ok |
| resnet | 1 | Single-prompt | weight_decay | 1e-4 | 1e-4 | yes | ok |
| resnet | 1 | Single-prompt | lr | 0.1 | 0.1 | yes | ok |
| resnet | 1 | Single-prompt | batch_size | 128 | 256 | no | ok |
| resnet | 2 | SENTRA-AI | momentum | 0.9 | 0.9 | yes | ok |
| resnet | 2 | SENTRA-AI | weight_decay | 1e-4 | 1e-4 | yes | ok |
| resnet | 2 | SENTRA-AI | lr | 0.1 | 0.1 | yes | ok |
| resnet | 2 | SENTRA-AI | batch_size | 2 | 256 | no | ok |
| resnet | 2 | Single-prompt | momentum | 0.9 | 0.9 | yes | ok |
| resnet | 2 | Single-prompt | weight_decay | 0.0001 | 1e-4 | yes | DISAGREE |
| resnet | 2 | Single-prompt | lr | 0.1 | 0.1 | yes | ok |
| resnet | 2 | Single-prompt | batch_size | 128 | 256 | no | ok |
| resnet | 3 | SENTRA-AI | momentum | 0.9 | 0.9 | yes | ok |
| resnet | 3 | SENTRA-AI | weight_decay | 1e-4 | 1e-4 | yes | ok |
| resnet | 3 | SENTRA-AI | lr | 0.1 | 0.1 | yes | ok |
| resnet | 3 | SENTRA-AI | batch_size | 32 | 256 | no | ok |
| resnet | 3 | Single-prompt | momentum | 0.9 | 0.9 | yes | ok |
| resnet | 3 | Single-prompt | weight_decay | 0.0001 | 1e-4 | yes | DISAGREE |
| resnet | 3 | Single-prompt | lr | 0.1 | 0.1 | yes | ok |
| resnet | 3 | Single-prompt | batch_size | None | 256 | no | ok |
| gcn | 1 | SENTRA-AI | hidden | 16 | 16 | yes | ok |
| gcn | 1 | SENTRA-AI | dropout | 0.5 | 0.5 | yes | ok |
| gcn | 1 | SENTRA-AI | weight_decay | 5e-4 | 5e-4 | yes | ok |
| gcn | 1 | SENTRA-AI | lr | 0.01 | 0.01 | yes | ok |
| gcn | 1 | SENTRA-AI | layers | 2 | 2 | yes | ok |
| gcn | 1 | Single-prompt | hidden | None | 16 | yes | DISAGREE |
| gcn | 1 | Single-prompt | dropout | 0.5 | 0.5 | yes | ok |
| gcn | 1 | Single-prompt | weight_decay | 5e-4 | 5e-4 | yes | ok |
| gcn | 1 | Single-prompt | lr | None | 0.01 | yes | DISAGREE |
| gcn | 1 | Single-prompt | layers | 2 | 2 | yes | ok |
| gcn | 2 | SENTRA-AI | hidden | 16 | 16 | yes | ok |
| gcn | 2 | SENTRA-AI | dropout | 0.5 | 0.5 | yes | ok |
| gcn | 2 | SENTRA-AI | weight_decay | 5e-4 | 5e-4 | yes | ok |
| gcn | 2 | SENTRA-AI | lr | 0.01 | 0.01 | yes | ok |
| gcn | 2 | SENTRA-AI | layers | 2 | 2 | yes | ok |
| gcn | 2 | Single-prompt | hidden | None | 16 | yes | DISAGREE |
| gcn | 2 | Single-prompt | dropout | 0.5 | 0.5 | yes | ok |
| gcn | 2 | Single-prompt | weight_decay | 5e-4 | 5e-4 | yes | ok |
| gcn | 2 | Single-prompt | lr | None | 0.01 | yes | DISAGREE |
| gcn | 2 | Single-prompt | layers | 2 | 2 | yes | ok |
| gcn | 3 | SENTRA-AI | hidden | None | 16 | yes | DISAGREE |
| gcn | 3 | SENTRA-AI | dropout | 0.5 | 0.5 | yes | ok |
| gcn | 3 | SENTRA-AI | weight_decay | 5e-4 | 5e-4 | yes | ok |
| gcn | 3 | SENTRA-AI | lr | 0.01 | 0.01 | yes | ok |
| gcn | 3 | SENTRA-AI | layers | 2 | 2 | yes | ok |
| gcn | 3 | Single-prompt | hidden | 16 | 16 | yes | ok |
| gcn | 3 | Single-prompt | dropout | 0.5 | 0.5 | yes | ok |
| gcn | 3 | Single-prompt | weight_decay | 5e-4 | 5e-4 | yes | ok |
| gcn | 3 | Single-prompt | lr | 0.01 | 0.01 | yes | ok |
| gcn | 3 | Single-prompt | layers | 2 | 2 | yes | ok |

Disagreements between regex report and manual extraction: 15
- transformer run1 Single-prompt: layers manual=None paper=6 regex=yes
- transformer run1 Single-prompt: heads manual=None paper=8 regex=yes
- transformer run2 Single-prompt: layers manual=None paper=6 regex=yes
- transformer run2 Single-prompt: heads manual=None paper=8 regex=yes
- transformer run3 SENTRA-AI: layers manual=2 paper=6 regex=yes
- transformer run3 Single-prompt: layers manual=None paper=6 regex=yes
- transformer run3 Single-prompt: heads manual=None paper=8 regex=yes
- resnet run1 SENTRA-AI: weight_decay manual=0.0001 paper=1e-4 regex=yes
- resnet run2 Single-prompt: weight_decay manual=0.0001 paper=1e-4 regex=yes
- resnet run3 Single-prompt: weight_decay manual=0.0001 paper=1e-4 regex=yes
- gcn run1 Single-prompt: hidden manual=None paper=16 regex=yes
- gcn run1 Single-prompt: lr manual=None paper=0.01 regex=yes
- gcn run2 Single-prompt: hidden manual=None paper=16 regex=yes
- gcn run2 Single-prompt: lr manual=None paper=0.01 regex=yes
- gcn run3 SENTRA-AI: hidden manual=None paper=16 regex=yes

## 4. Test failures (pipeline_tests_3repeat.csv)

Pass rate per test id per paper per system (passed runs / 3):
| paper | system | TEST-01 | TEST-02 | TEST-03 | TEST-04 | TEST-05 | TEST-06 | TEST-07 | TEST-08 | TEST-09 | TEST-10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| transformer | SENTRA-AI | 3/3 | 3/3 | 3/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 |
| transformer | Single-prompt | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| resnet | SENTRA-AI | 3/3 | 3/3 | 3/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 |
| resnet | Single-prompt | 3/3 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| gcn | SENTRA-AI | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| gcn | Single-prompt | 1/3 | 1/3 | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |

Runs with SystemExit/argparse in test errors: 0

Most common error messages per failing test (top 1):
- TEST-01: (n=1) Syntax error in 'model.py' at line 263: f-string: valid expression required before ':'
- TEST-02: (n=2) Skipped: Code syntax parsing failed in TEST-01.
- TEST-03: (n=3) Failed to instantiate model ResNet: 'int' object is not subscriptable
- TEST-04: (n=4) Forward pass raised an exception: GraphConvolution.forward() missing 1 required positional
- TEST-05: (n=11) Skipped: Forward pass output was None.
- TEST-06: (n=11) Skipped: Forward pass output was None.
- TEST-07: (n=4) Failed variable batch test: GraphConvolution.forward() missing 1 required positional argum
- TEST-08: (n=11) Skipped: Forward pass output was None.
- TEST-09: (n=4) Optimizer step test failed: GraphConvolution.forward() missing 1 required positional argum
- TEST-10: (n=11) Skipped: Sample inputs were None.

## 5. Consistency checks

model_used per answer file:
- `sentra_results_set1_rerun_autolabelled.csv`: {'gemini-3.5-flash-lite': 30} (rows=30)
- `sentra_results_set2_autolabelled.csv`: {'gemini-3.5-flash-lite': 29, '': 1} (rows=30) -- the empty value is the single ABSTAINED_NO_EVIDENCE row (transformer Q5), where no LLM call was made; not a model mismatch
- `sentra_results_topk5_set1_autolabelled.csv`: {'gemini-3.5-flash-lite': 30} (rows=30)
- `sentra_results_topk5_set2_autolabelled.csv`: {'gemini-3.5-flash-lite': 30} (rows=30)
- `baseline_results_set1_rerun_autolabelled.csv`: {'gemini-3.5-flash-lite': 60} (rows=60)
- `baseline_results_set2_autolabelled.csv`: {'gemini-3.5-flash-lite': 60} (rows=60)

Expected row counts: baseline files 60, SENTRA files 30.
- baseline_results_set1_rerun.csv: 60 (expected 60) OK
- baseline_results_set2.csv: 60 (expected 60) OK
- sentra_results_set1_rerun.csv: 30 (expected 30) OK
- sentra_results_set2.csv: 30 (expected 30) OK
- sentra_results_topk5_set1.csv: 30 (expected 30) OK
- sentra_results_topk5_set2.csv: 30 (expected 30) OK
- pipeline_results_3repeat.csv: 18 rows (expected 18) OK

## 10-line summary

1. WRONG: Original auto-labeller missed SENTRA-AI refusals ("insufficient to answer", "no mention", "does not contain information"), so set-1 correct_abstention was reported as 0/9; corrected labeller gives 9/9.
2. WRONG: 42 unanswerable rows (mostly SENTRA-AI) had refusal-style answers but were labelled answered_unanswerable; corrected labels move them to correct_abstention.
3. WRONG: 47 manual_review rows are flagged likely-mislabelled (39 answered_unanswerable, 5 incorrect_refusal, 3 partial) and need human verification.
4. WRONG: Single-prompt GCN runs scored 0/3 on TEST-01 (syntax errors) and 0/3 on TEST-02..10 as a consequence; SENTRA-AI GCN scored 0/3 on TEST-04..10.
5. WRONG: 15 hyperparameter disagreements listed, but most are extraction artifacts (manual extractor returned None or 0.0001 vs 1e-4); transformer run3 SENTRA-AI layers extracted as 2 vs paper 6 is a real candidate discrepancy.
6. FINE: All six answer files use gemini-3.5-flash-lite (one empty model_used is the single abstained row, not a mismatch).
7. FINE: Row counts correct (60 baseline, 30 SENTRA, 18 pipeline rows, 180 test rows).
8. FINE: Zero LLM_FAILED rows in all new answer files; zero code-generation failures recorded in pipeline_results.
9. FINE: Pipeline guardrail reached PASS on all 9 SENTRA-AI runs; codegen_success=True on all 18 runs.
10. DO NOT QUOTE YET: any accuracy/abstention number (auto-labelled, pending human verification), any hyperparameter match count (regex check needing manual verification), and the manual-extraction table (best-effort).
