"""Create a separate revised Markdown draft; leave source manuscript untouched."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "RESEARCH_PAPER.md"
OUTPUT = ROOT / "RESEARCH_PAPER_revised.md"

ABSTRACT = """## Abstract

Translating machine-learning research papers into executable implementations requires both evidence retrieval and software validation. SENTRA-AI is a local multi-agent prototype that combines session-scoped retrieval-augmented generation, an evidence guardrail, modular PyTorch code generation, and a ten-tier dynamic test harness. The repository provides implementation and unit-test evidence for these components, as well as saved three-repeat code-generation experiments on Transformer, ResNet, and graph-convolutional-network papers, a guardrail truncation stress test, a RAG-only baseline, three additional paper runs, and a chunk-retrieval experiment. A harness retest found discrepancies in saved outcomes: Transformer/SENTRA-AI run 1 is recorded historically as 10/10 but both the preserved pre-edit harness and current harness return 3/10 on its saved project; this result remains unreconciled. The available results therefore support a description of the prototype and its observed test behavior, not a superiority claim. Human answer/evidence annotations and inter-annotator agreement are pending. We report the recorded experiments with explicit limitations and do not compare our heuristic metrics directly with metrics from other publications.
"""

RESULTS = """### 4.3 Available local experimental evidence

The local CSVs contain a three-repeat evaluation on Transformer, ResNet, and GCN. The original stored test records sum to 83/270 test rows passed across three systems. A separate Phase 5 retest of the 27 saved projects records 85/270. By system, original stored → retested counts are: SENTRA-AI 41/90 → 34/90; Single-prompt 18/90 → 24/90; and RAG-only 24/90 → 27/90. These counts are individual test rows, not independent samples or paper-level success rates. Many failures in later tiers follow an earlier model input/forward failure.

The Transformer/SENTRA-AI run 1 original record is 10/10, while both the backup pre-edit harness and current harness return 3/10 when rerun on the same saved generated project. The forward failure is an integer-index dtype mismatch in an embedding. The origin of the historical mismatch is unresolved; the 10/10 result is not used as a valid comparator. The other system-level results also vary by paper and should not be summarized as a general ranking. See `results/pipeline_tests_3repeat.csv`, `results/pipeline_tests_ragonly.csv`, and `results/pipeline_tests_retested.csv`.

The Phase 1 guardrail stress CSV records zero halts in nine full-paper ML trials and zero halts in nine two-page truncated-paper trials. The unrelated cooking PDF was rejected in three of three recorded trials. Since truncation is only a proxy for missing evidence, this experiment does not establish a general false-acceptance rate.

The Phase 2 RAG-only baseline records 24/90 passed test rows. The new-paper experiment includes ViT (arXiv:2010.11929), DCGAN (1511.06434), and U-Net (1505.04597). Across generated projects it records 69/240 passing test rows; the three ViT/SENTRA-AI runs halted before generation. The evaluation slots call the papers transformer/resnet/gcn, respectively, and these labels should not be interpreted as task-equivalence evidence.

The chunking experiment uses 14 questions per paper, seven from each of two question sets, and records recall@3 and recall@5 from verified key strings. The baseline (500,50) recall@3/recall@5 is 0.643/0.643 for Transformer, 0.857/0.857 for ResNet, and 0.786/0.786 for GCN. This measures retrieval recall only, not answer correctness or code quality.

### 4.4 Results requiring author verification

The inherited manuscript's comparative values (including 87.5% hallucination reduction, 94.2% syntax pass rate, 91.8% ten-tier pass rate, and cross-paper faithfulness comparisons) are not reproducible from the verified local evaluation outputs reviewed for this revision. They are withdrawn from this draft's empirical claims pending a traceable data dictionary, source-row calculations, independent labels where applicable, and reconciliation of the historical Transformer run. No model-superiority claim is made.

The new-paper hyperparameter review CSV contains 138 code-extracted values. For 79 entries no matching paper-text line was found by the existing checker. All 79 are explicitly pending manual verification; they are not counted as matches or correct values.

"""

RELATED = """## 5. Related work and novelty scope

Retrieval-augmented generation combines parametric language models with retrieved non-parametric passages (Lewis et al., 2020). Research-facing systems such as PaperQA retrieve scientific literature and synthesize answers with source relevance assessment (White et al., 2023). Citation evaluation (ALCE) and RAG evaluation frameworks (RAGAS) study answer support and retrieval/generation quality; Self-RAG uses learned reflection tokens to adapt retrieval and critique. These works establish that retrieval, provenance, and factuality evaluation are existing research directions; their reported metrics use different datasets, tasks, judges, and definitions and are not directly comparable with SENTRA-AI's local keyword-overlap score.

Multi-agent software-development frameworks such as MetaGPT and ChatDev organize specialized roles and collaboration for general software tasks. ReAct interleaves reasoning and tool actions. PaperCoder (Paper2Code) is especially close in task scope: its published work describes multi-agent planning, analysis, and modular code generation from machine-learning papers, with model- and human-based evaluation. Therefore, paper-to-code generation, multi-agent decomposition, retrieval, citations, or automated testing are not claimed as individually novel here.

The defensible contribution is the particular implemented integration in this repository: session-isolated, page-provenance retrieval; requirement-level evidence states and a bounded evidence-revision gate; modular PyTorch generation with SPEC/ASSUMED/DEFERRED annotations; and a local ten-tier test harness. This is a systems contribution and a testable implementation design, not proof of superior performance or a claim that no prior system has a similar combination. The comparative literature table and verified source links are in `results/related_work_comparison.csv`.

"""

IMPLEMENTATION = """## 6. Implementation

The local application is implemented in Python and uses PyTorch, FAISS, PyMuPDF, sentence-transformers, and Streamlit. The system contains document retrieval, domain routing, evidence checking, code-generation, and ML-testing components. The testing agent defines ten sequential test tiers, but saved-project results do not support the illustrative 10/10 success display in the inherited manuscript; this revision reports actual stored and retested counts in Section 4.3. Generated-project test outcomes are dependent across tiers, and a passing structural test should not be read as proof of reproduction of the source paper's training results.
"""

CONCLUSION = """## 7. Conclusion and limitations

SENTRA-AI is a prototype for evidence-linked ML paper analysis and code generation. Its local implementation combines document retrieval, a domain gateway, an evidence guardrail, modular code synthesis, and dynamic ML checks. The available component unit tests pass on their synthetic/mock cases, while the saved generated projects show numerous shape, signature, syntax, and downstream test failures. The Phase 5 retest also exposed an unresolved historical Transformer/SENTRA-AI test discrepancy. These observations motivate further evaluation rather than a claim of guaranteed correctness.

Limitations include three core papers in the original code experiment, only three additional paper runs per system, no QA evaluation on those added papers, a truncation proxy for missing evidence, retrieval-only chunking metrics, non-comparable per-agent evidence denominators, and empty human annotation fields. Seventy-nine new-paper hyperparameter entries lack a matched paper-text line. Two-annotator correctness/evidence labels and Cohen's kappa remain pending. The current heuristic faithfulness estimate is not human-calibrated. The exact reviewer letter was not found in the local workspace, so a response matrix can only map the supplied revision requirements until actual reviewer comments are provided.

Future work should first reconcile stored and rerun test records, complete independent answer/evidence annotation and adjudication, manually verify the 79 hyperparameter entries, broaden held-out paper evaluation, and evaluate against current paper-to-code systems using aligned tasks and metrics. Only after these steps should comparative performance claims be reconsidered.
"""

CONTRIBUTIONS = """### Core Contributions
- **Session-scoped evidence retrieval:** Page-aware paper text retrieval using the repository's configured embedding and FAISS components. The chunking experiment measures key-string retrieval recall; it does not establish answer correctness.
- **Requirement-level evidence gate:** A bounded guardrail workflow that records evidence states and can halt code generation when specifications are unresolved. In the recorded stress test it did not halt on any of nine truncated-paper trials, so this is not a zero-hallucination guarantee.
- **ML code-generation workflow:** Architecture-family routing and multi-file PyTorch generation with specification annotations; saved projects are evaluated separately rather than assumed correct.
- **Local dynamic test harness:** Ten structural/numerical checks are run against generated projects. The Phase 5 retest records 85/270 passing test rows, with an unresolved Transformer/SENTRA-AI run 1 discrepancy.
"""


def replace_between(text: str, start: str, end: str, replacement: str) -> str:
    start_i = text.find(start)
    if start_i < 0:
        raise ValueError(f"start marker missing: {start}")
    end_i = text.find(end, start_i + len(start))
    if end_i < 0:
        raise ValueError(f"end marker missing: {end}")
    return text[:start_i] + replacement.rstrip() + "\n\n" + text[end_i:]


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    text = SOURCE.read_text(encoding="utf-8")
    text = replace_between(text, "### Core Contributions", "---\n\n## 2. System Architecture", CONTRIBUTIONS.rstrip())
    text = text.replace(
        "If a requirement lacks paper backing (e.g. an LLM hallucinated `batch_size = 64`), the engine triggers a targeted search query. If evidence remains unverified after $K_{\\max} = 3$ iterations, the status switches to `EVIDENCE_UNRESOLVED`, halting code generation to maintain strict zero-hallucination integrity.",
        "If a requirement lacks paper backing (e.g. a candidate `batch_size = 64`), the implementation can trigger a targeted search query. If the requirement remains unverified after the configured bounded attempts, the workflow is designed to mark it `EVIDENCE_UNRESOLVED` and halt code generation. This is a gate behavior, not a guarantee that every unsupported specification will be detected: the recorded stress test did not halt on any of nine truncated-paper ML trials.",
    )
    text = text.replace(
        "SENTRA-AI guarantees $\\mathcal{G} = 1.0$ prior to triggering code generation; any run with $\\mathcal{G} < 1.0$ is halted at the Guardrail state.",
        "The implementation uses the requirement evidence states to gate code generation. The threshold-based ratio is an implementation metric, not a human-validated faithfulness score or a guarantee of complete support; the Phase 1 stress test is reported in Section 4.3.",
    )
    text = replace_between(text, "## Abstract", "**Keywords:**", ABSTRACT.rstrip())
    text = text.replace(
        "**Keywords:** Multi-Agent Systems, Code Generation, Reproducible AI, Retrieval-Augmented Generation (RAG), Automated Testing, Neural Network Engineering.",
        "**Keywords:** machine-learning code generation, evidence-grounded systems, retrieval-augmented generation, dynamic testing, reproducibility.",
    )
    text = replace_between(text, "### 4.3 Empirical Performance Comparison", "## 5. Related Work", RESULTS.rstrip())
    text = replace_between(text, "## 5. Related Work", "## 6. Implementation & User Interface", RELATED.rstrip())
    text = replace_between(text, "## 6. Implementation & User Interface", "## 7. Conclusion & Future Work", IMPLEMENTATION.rstrip())
    text = replace_between(text, "## 7. Conclusion & Future Work", "## References", CONCLUSION.rstrip())
    text = text.replace(
        "11. Kim, M., Mao, J., Kim, T., & Nam, J. (2025). PaperCoder: Translating research papers into code repositories with multi-agent LLMs. *arXiv preprint arXiv:2504.17192*.",
        "11. Seo, M., et al. (2026). Paper2Code: Automating Code Generation from Scientific Papers in Machine Learning (PaperCoder). *International Conference on Learning Representations (ICLR 2026)*. arXiv:2504.17192.",
    )
    text = text.replace(
        "10. Yan, S., Gu, J., Zhu, Y., & Lan, Z. (2024). CRAG — Comprehensive RAG benchmark. *arXiv preprint arXiv:2406.04744*.",
        "10. Yang, X., et al. (2024). CRAG — Comprehensive RAG Benchmark. *NeurIPS 2024 Datasets and Benchmarks*. arXiv:2406.04744.",
    )
    text += (
        "\n14. White, A., et al. (2023). PaperQA: Retrieval-Augmented Generative Agent for Scientific Research. arXiv:2312.07559.\n"
        "15. Gao, T., et al. (2023). Enabling Large Language Models to Generate Text with Citations. *Proceedings of EMNLP 2023*. arXiv:2305.14627.\n"
        "16. Liu, J., et al. (2023). Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation. arXiv:2305.01210.\n"
        "17. Yao, S., et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *International Conference on Learning Representations (ICLR 2023)*. arXiv:2210.03629.\n"
    )
    text = text.replace(
        "SENTRA-AI enforces strict evidence grounding and guarantees syntax and structural correctness.",
        "SENTRA-AI implements an evidence-gated workflow and a test harness; the saved project results show that generated-code validity is not guaranteed.",
    )
    text = (
        "> Revision draft generated from local evidence. This does not incorporate an actual reviewer letter (none was located), and must receive author and human-annotation review before submission.\n\n"
        + text
    )
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
