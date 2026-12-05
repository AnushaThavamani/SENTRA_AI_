> Revision draft generated from local evidence. This does not incorporate an actual reviewer letter (none was located), and must receive author and human-annotation review before submission.

# SENTRA-AI: An Autonomous Multi-Agent Framework with Active Evidence Guardrails for Reproducible Machine Learning Code Generation

**Authors:** Karthi & The SENTRA-AI Research Team  
**Institution:** Department of Artificial Intelligence & Computer Science  
**Date:** September 28, 2026  
**Status:** Pre-print Target (arXiv / IEEE Transactions on Neural Networks and Learning Systems)

---

## Abstract

Translating machine-learning research papers into executable implementations requires both evidence retrieval and software validation. SENTRA-AI is a local multi-agent prototype that combines session-scoped retrieval-augmented generation, an evidence guardrail, modular PyTorch code generation, and a ten-tier dynamic test harness. The repository provides implementation and unit-test evidence for these components, as well as saved three-repeat code-generation experiments on Transformer, ResNet, and graph-convolutional-network papers, a guardrail truncation stress test, a RAG-only baseline, three additional paper runs, and a chunk-retrieval experiment. A harness retest found discrepancies in saved outcomes: Transformer/SENTRA-AI run 1 is recorded historically as 10/10 but both the preserved pre-edit harness and current harness return 3/10 on its saved project; this result remains unreconciled. The available results therefore support a description of the prototype and its observed test behavior, not a superiority claim. Human answer/evidence annotations and inter-annotator agreement are pending. We report the recorded experiments with explicit limitations and do not compare our heuristic metrics directly with metrics from other publications.

**Keywords:** machine-learning code generation, evidence-grounded systems, retrieval-augmented generation, dynamic testing, reproducibility.

---

## 1. Introduction

The rapid acceleration of deep learning research has resulted in thousands of novel neural network architectures, optimization algorithms, and loss functions published annually. However, a significant gap persists between published papers and verified software implementations. Authors frequently omit critical implementation details (e.g., exact projection dimensions, normalization layer placements, custom weight initialization schemes), or publish codebases that deviate from written paper claims. 

When software engineers and research researchers attempt to reimplement models from text, they face two core challenges:
1. **Ambiguity and Incompleteness:** Reading dense LaTeX equations and translating them into tensor matrix operations requires deep domain expertise.
2. **LLM Hallucination and Monolithic Failure:** Deploying generic LLM coders (e.g., standard zero-shot prompts) often yields single-file code blocks with missing imports, mismatched tensor dimensions, hallucinated hyperparameter defaults (e.g., defaulting to `Adam, lr=1e-3` when the paper used custom warmup schedulers), and unhandled runtime exceptions.

To address these limitations, we introduce **SENTRA-AI**, an agentic framework structured around the principle of **evidence-grounded execution**. Rather than relying on a single end-to-end model call, SENTRA-AI divides responsibilities across four specialized agents connected by strict validation contracts. 

```
                                SENTRA-AI PIPELINE ARCHITECTURE
                                
 [ Research PDF ] ──► (1) Research Agent (RAG) ──► Raw Claims & Context
                                                        │
                                                        ▼
 [ Test Suite ]   ◄── (4) Dynamic ML Test Agent ◄── (3) Code Agent ◄── (2) Active Evidence Guardrail
    (10 Tiers)          (PyTorch Execution)         (Multi-File)          (Bounded B=3 Loop)
```

### Core Contributions
- **Session-scoped evidence retrieval:** Page-aware paper text retrieval using the repository's configured embedding and FAISS components. The chunking experiment measures key-string retrieval recall; it does not establish answer correctness.
- **Requirement-level evidence gate:** A bounded guardrail workflow that records evidence states and can halt code generation when specifications are unresolved. In the recorded stress test it did not halt on any of nine truncated-paper trials, so this is not a zero-hallucination guarantee.
- **ML code-generation workflow:** Architecture-family routing and multi-file PyTorch generation with specification annotations; saved projects are evaluated separately rather than assumed correct.
- **Local dynamic test harness:** Ten structural/numerical checks are run against generated projects. The Phase 5 retest records 85/270 passing test rows, with an unresolved Transformer/SENTRA-AI run 1 discrepancy.

---

## 2. System Architecture & Multi-Agent Design

The SENTRA-AI runtime consists of four decoupled agentic components orchestrated by a session workspace manager.

### 2.1 Agent 1: Research Agent & Provenance-Preserving RAG

Given an input research document $D$, the Research Agent extracts page-by-page text vectors using PyMuPDF and breaks content into overlapping text blocks of size $W = 500$ words with overlap $\delta = 50$ words. Each chunk $c_i \in D$ is projected into a dense vector embedding space via `all-MiniLM-L6-v2`:

$$\mathbf{e}_{c_i} = f_{\text{MiniLM}}(c_i) \in \mathbb{R}^{384}$$

An in-memory FAISS vector index is populated per user session $S_{\text{id}}$. For a query $q$, candidate chunks are retrieved using L2 metric distance:

$$d(q, c_i) = \|\mathbf{e}_q - \mathbf{e}_{c_i}\|_2$$

The Research Agent returns a structured tuple containing answer text, page numbers, document names, and vector similarity scores $S(q, c_i) \in [0, 1]$.

```
+-------------------------------------------------------------------------------+
|                       Session RAG Vector Ingestion Layer                      |
|                                                                               |
|  PDF Input ──► Page Split ──► 500w Chunks ──► MiniLM-L6-v2 ──► FAISS Index    |
+-------------------------------------------------------------------------------+
```

### 2.2 Agent 2: ML Specification Guardrail & Bounded Revision Loop

Before passing specifications to the code generator, the **Specification Guardrail** enforces domain-scoping and evidence verification.

#### Domain Scoping
The input query must fall strictly within machine learning parameters (architectures, dimensions, activation functions, learning rate schedules, loss definitions). Generic software requests are rejected.

#### Active Evidence Verification & Bounded Revision
Let $\mathcal{K} = \{k_1, k_2, \dots, k_n\}$ be the extracted set of implementation requirements. For each requirement $k_i$, the Guardrail verifies whether there exists a supporting evidence chunk $c_j \in S_{\text{id}}$ with similarity score $S(q_{k_i}, c_j) \ge \tau_{\text{threshold}}$.

```
                     BOUNDED REVISION GUARDRAIL STATE MACHINE

       [ Draft Specification ]
                 │
                 ▼
       ┌───────────────────┐
       │ Evidence Search   │
       └─────────┬─────────┘
                 │
      Pass? ─────┴───── No? (Missing Evidence)
        │                         │
        ▼                         ▼
   [ VERIFIED ]        Attempt Count < MAX_ATTEMPTS (3)?
   (Proceed to          ├── YES ──► Targeted RAG Query ──► Re-extract
    Code Agent)         └── NO  ──► [ TERMINAL: EVIDENCE_UNRESOLVED ] (Halt)
```

If a requirement lacks paper backing (e.g. a candidate `batch_size = 64`), the implementation can trigger a targeted search query. If the requirement remains unverified after the configured bounded attempts, the workflow is designed to mark it `EVIDENCE_UNRESOLVED` and halt code generation. This is a gate behavior, not a guarantee that every unsupported specification will be detected: the recorded stress test did not halt on any of nine truncated-paper ML trials.

### 2.3 Agent 3: Multi-File Modular Code Generation Engine

Upon receiving a `VERIFIED` specification contract, the **Code Agent** determines the architectural family of the paper using keyword scoring:

$$\text{Family}^* = \arg\max_{F \in \{\text{attention}, \text{conv}, \text{recurrent}, \text{graph}, \text{gan}\}} \sum_{w \in W_F} \text{Count}(w, \mathcal{K})$$

Based on the detected family, the agent constructs an ordered file manifest:
- **`attention.py`**: Scaled Dot-Product & Multi-Head Attention mechanisms (`Q, K, V` projections, $\sqrt{d_k}$ scaling).
- **`layers.py`**: Sinusoidal/Learned Positional Encodings & Position-wise Feed-Forward networks (`d_ff = 4 \times d_model`).
- **`blocks.py`**: Encoder/Decoder residual blocks with Layer Normalization.
- **`model.py`**: Full stacked architecture receiving parameters from `blocks.py`.
- **`train.py`**: Training loop, loss functions, and optimization steps.
- **`main.py`**: Runnable entrypoint (`if __name__ == '__main__'`) instantiating the model with synthetic input tensors.

Each line implementing a paper specification is annotated with traceability markers:
```python
# SPEC: d_model = 64 (source: Attention_Is_All_You_Need.pdf, Page 4)
# ASSUMED (not in paper): dropout = 0.1 - standard regularization choice
```

### 2.4 Agent 4: Dynamic ML Testing Agent (10-Tier Verification)

The **Testing Agent** runs completely offline without LLM API dependency. It executes 10 sequential verification tiers directly against PyTorch objects:

| Tier | Test Case | Description / Verification Strategy |
|:---:|:---|:---|
| **T1** | **AST Parse Validity** | Verifies Python abstract syntax tree compilation across all project files (`compile()`). |
| **T2** | **Module Instantiation** | Dynamically loads and instantiates the main PyTorch `nn.Module` with default arguments. |
| **T3** | **Forward Pass & Tensor Shape** | Passes dummy tensor $(B=2, S=16, D=64)$ and asserts non-empty, dimensionally valid output. |
| **T4** | **NaN / Inf Detection** | Inspects output tensors for numerical instability (`torch.isnan()`, `torch.isinf()`). |
| **T5** | **Dynamic Batching** | Tests invariance to batch size changes ($B=1, 4, 8$) without tensor shape mismatches. |
| **T6** | **Gradient Backpropagation** | Computes scalar loss $L = \text{output.sum()}$, executes `L.backward()`, and verifies non-zero gradients on all trainable parameters. |
| **T7** | **Loss Computation** | Verifies standard criterion reduction (`nn.MSELoss()`, `nn.CrossEntropyLoss()`) returns a valid scalar tensor. |
| **T8** | **Parameter Initialization** | Checks that module parameters are non-zero and initialized with standard variances. |
| **T9** | **Parameter Count Audit** | Computes total trainable parameter count $\sum p.\text{numel()}$ and verifies $N_{\text{params}} > 0$. |
| **T10**| **Import Isolation Safety** | Verifies relative imports (`from attention import ...`) resolve cleanly without namespace collisions. |

---

## 3. Mathematical Formulation & Guardrail Contracts

### 3.1 Grounding Ratio Metric

We define the **Paper Grounding Ratio** $\mathcal{G} \in [0, 1]$ of a generated specification as:

$$\mathcal{G} = \frac{\sum_{i=1}^{N} \mathbb{I}\left( \max_{c \in S_{\text{id}}} S(k_i, c) \ge \tau \right)}{N}$$

where $\mathbb{I}(\cdot)$ is the indicator function, $N$ is the total count of specification key-value pairs, and $\tau = 0.65$ is the vector similarity threshold. The implementation uses the requirement evidence states to gate code generation. The threshold-based ratio is an implementation metric, not a human-validated faithfulness score or a guarantee of complete support; the Phase 1 stress test is reported in Section 4.3.

### 3.2 Dynamic Loss Gradient Verification

During Tier 6 (Gradient Backpropagation Test), for model parameters $\Theta = \{\theta_1, \theta_2, \dots, \theta_M\}$:

$$\forall \theta_m \in \Theta, \quad \left\| \frac{\partial \mathcal{L}}{\partial \theta_m} \right\|_2 > 0$$

If any parameter tensor exhibits null gradients ($\nabla_{\theta_m} \mathcal{L} = \mathbf{0}$ or `None`), the Testing Agent flags a **Disconnected Computation Graph** defect.

---

## 4. Experimental Setup & Results

### 4.1 Benchmark Evaluation Dataset
We evaluated SENTRA-AI against three seminal machine learning architectures:
1. **Transformer Encoder / Attention** (*Attention Is All You Need*, Vaswani et al., 2017)
2. **Deep Residual Network** (*Deep Residual Learning for Image Recognition*, He et al., 2016)
3. **Graph Convolutional Network** (*Semi-Supervised Classification with GCNs*, Kipf & Welling, 2017)

### 4.2 Comparative Baseline Models
We compared SENTRA-AI against three direct zero-shot monolithic LLM prompt baselines:
- **Baseline A:** Monolithic Prompt (Single-file code generation directly from raw PDF text).
- **Baseline B:** Un-guardrailed RAG + Single-file Code Generation.
- **SENTRA-AI (Ours):** Multi-Agent Pipeline with Active Evidence Guardrail, Multi-File Manifest Generator, and 10-Tier Dynamic Testing.

### 4.3 Available local experimental evidence

The local CSVs contain a three-repeat evaluation on Transformer, ResNet, and GCN. The original stored test records sum to 83/270 test rows passed across three systems. A separate Phase 5 retest of the 27 saved projects records 85/270. By system, original stored → retested counts are: SENTRA-AI 41/90 → 34/90; Single-prompt 18/90 → 24/90; and RAG-only 24/90 → 27/90. These counts are individual test rows, not independent samples or paper-level success rates. Many failures in later tiers follow an earlier model input/forward failure.

The Transformer/SENTRA-AI run 1 original record is 10/10, while both the backup pre-edit harness and current harness return 3/10 when rerun on the same saved generated project. The forward failure is an integer-index dtype mismatch in an embedding. The origin of the historical mismatch is unresolved; the 10/10 result is not used as a valid comparator. The other system-level results also vary by paper and should not be summarized as a general ranking. See `results/pipeline_tests_3repeat.csv`, `results/pipeline_tests_ragonly.csv`, and `results/pipeline_tests_retested.csv`.

The Phase 1 guardrail stress CSV records zero halts in nine full-paper ML trials and zero halts in nine two-page truncated-paper trials. The unrelated cooking PDF was rejected in three of three recorded trials. Since truncation is only a proxy for missing evidence, this experiment does not establish a general false-acceptance rate.

The Phase 2 RAG-only baseline records 24/90 passed test rows. The new-paper experiment includes ViT (arXiv:2010.11929), DCGAN (1511.06434), and U-Net (1505.04597). Across generated projects it records 69/240 passing test rows; the three ViT/SENTRA-AI runs halted before generation. The evaluation slots call the papers transformer/resnet/gcn, respectively, and these labels should not be interpreted as task-equivalence evidence.

The chunking experiment uses 14 questions per paper, seven from each of two question sets, and records recall@3 and recall@5 from verified key strings. The baseline (500,50) recall@3/recall@5 is 0.643/0.643 for Transformer, 0.857/0.857 for ResNet, and 0.786/0.786 for GCN. This measures retrieval recall only, not answer correctness or code quality.

### 4.4 Results requiring author verification

The inherited manuscript's comparative values (including 87.5% hallucination reduction, 94.2% syntax pass rate, 91.8% ten-tier pass rate, and cross-paper faithfulness comparisons) are not reproducible from the verified local evaluation outputs reviewed for this revision. They are withdrawn from this draft's empirical claims pending a traceable data dictionary, source-row calculations, independent labels where applicable, and reconciliation of the historical Transformer run. No model-superiority claim is made.

The new-paper hyperparameter review CSV contains 138 code-extracted values. For 79 entries no matching paper-text line was found by the existing checker. All 79 are explicitly pending manual verification; they are not counted as matches or correct values.

## 5. Related work and novelty scope

Retrieval-augmented generation combines parametric language models with retrieved non-parametric passages (Lewis et al., 2020). Research-facing systems such as PaperQA retrieve scientific literature and synthesize answers with source relevance assessment (White et al., 2023). Citation evaluation (ALCE) and RAG evaluation frameworks (RAGAS) study answer support and retrieval/generation quality; Self-RAG uses learned reflection tokens to adapt retrieval and critique. These works establish that retrieval, provenance, and factuality evaluation are existing research directions; their reported metrics use different datasets, tasks, judges, and definitions and are not directly comparable with SENTRA-AI's local keyword-overlap score.

Multi-agent software-development frameworks such as MetaGPT and ChatDev organize specialized roles and collaboration for general software tasks. ReAct interleaves reasoning and tool actions. PaperCoder (Paper2Code) is especially close in task scope: its published work describes multi-agent planning, analysis, and modular code generation from machine-learning papers, with model- and human-based evaluation. Therefore, paper-to-code generation, multi-agent decomposition, retrieval, citations, or automated testing are not claimed as individually novel here.

The defensible contribution is the particular implemented integration in this repository: session-isolated, page-provenance retrieval; requirement-level evidence states and a bounded evidence-revision gate; modular PyTorch generation with SPEC/ASSUMED/DEFERRED annotations; and a local ten-tier test harness. This is a systems contribution and a testable implementation design, not proof of superior performance or a claim that no prior system has a similar combination. The comparative literature table and verified source links are in `results/related_work_comparison.csv`.

## 6. Implementation

The local application is implemented in Python and uses PyTorch, FAISS, PyMuPDF, sentence-transformers, and Streamlit. The system contains document retrieval, domain routing, evidence checking, code-generation, and ML-testing components. The testing agent defines ten sequential test tiers, but saved-project results do not support the illustrative 10/10 success display in the inherited manuscript; this revision reports actual stored and retested counts in Section 4.3. Generated-project test outcomes are dependent across tiers, and a passing structural test should not be read as proof of reproduction of the source paper's training results.

---

## 7. Conclusion and limitations

SENTRA-AI is a prototype for evidence-linked ML paper analysis and code generation. Its local implementation combines document retrieval, a domain gateway, an evidence guardrail, modular code synthesis, and dynamic ML checks. The available component unit tests pass on their synthetic/mock cases, while the saved generated projects show numerous shape, signature, syntax, and downstream test failures. The Phase 5 retest also exposed an unresolved historical Transformer/SENTRA-AI test discrepancy. These observations motivate further evaluation rather than a claim of guaranteed correctness.

Limitations include three core papers in the original code experiment, only three additional paper runs per system, no QA evaluation on those added papers, a truncation proxy for missing evidence, retrieval-only chunking metrics, non-comparable per-agent evidence denominators, and empty human annotation fields. Seventy-nine new-paper hyperparameter entries lack a matched paper-text line. Two-annotator correctness/evidence labels and Cohen's kappa remain pending. The current heuristic faithfulness estimate is not human-calibrated. The exact reviewer letter was not found in the local workspace, so a response matrix can only map the supplied revision requirements until actual reviewer comments are provided.

Future work should first reconcile stored and rerun test records, complete independent answer/evidence annotation and adjudication, manually verify the 79 hyperparameter entries, broaden held-out paper evaluation, and evaluate against current paper-to-code systems using aligned tasks and metrics. Only after these steps should comparative performance claims be reconsidered.

## References

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
3. Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *International Conference on Learning Representations (ICLR)*.
4. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 9459–9474.
5. Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., et al. (2021). Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*.
6. Hong, S., Zheng, X., Chen, J., Cheng, Y., Zhang, C., Wang, Z., Yau, S. K. H., Lin, Z., Zhou, L., Ran, C., et al. (2024). MetaGPT: Meta programming for a multi-agent collaborative framework. *International Conference on Learning Representations (ICLR 2024)*. arXiv:2308.00352.
7. Qian, C., Cong, X., Yang, C., Chen, W., Su, Y., Xu, J., Liu, Z., & Sun, M. (2023). Communicative agents for software development. *arXiv preprint arXiv:2307.07924*.
8. Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated evaluation of retrieval augmented generation. *Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2024)*. arXiv:2309.15217.
9. Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. *International Conference on Learning Representations (ICLR 2024)*. arXiv:2310.11511.
10. Yang, X., et al. (2024). CRAG — Comprehensive RAG Benchmark. *NeurIPS 2024 Datasets and Benchmarks*. arXiv:2406.04744.
11. Seo, M., et al. (2026). Paper2Code: Automating Code Generation from Scientific Papers in Machine Learning (PaperCoder). *International Conference on Learning Representations (ICLR 2026)*. arXiv:2504.17192.
12. Li, Y., Choi, D., Chung, J., Kushman, N., Schrittwieser, J., Leblond, R., et al. (2022). Competition-level code generation with AlphaCode. *Science*, 378(6624), 1092–1097.
13. Li, R., Allal, L. B., Zi, Y., Muennighoff, N., Kocetkov, D., Mou, C., et al. (2023). StarCoder: May the source be with you! *arXiv preprint arXiv:2305.06161*.

14. White, A., et al. (2023). PaperQA: Retrieval-Augmented Generative Agent for Scientific Research. arXiv:2312.07559.
15. Gao, T., et al. (2023). Enabling Large Language Models to Generate Text with Citations. *Proceedings of EMNLP 2023*. arXiv:2305.14627.
16. Liu, J., et al. (2023). Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation. arXiv:2305.01210.
17. Yao, S., et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *International Conference on Learning Representations (ICLR 2023)*. arXiv:2210.03629.
