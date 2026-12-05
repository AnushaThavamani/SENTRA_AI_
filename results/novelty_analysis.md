# Novelty and related-work analysis

## Evidence basis

The comparison in [related_work_comparison.csv](./related_work_comparison.csv) uses the linked arXiv records and publication metadata for RAG, scientific QA, citation evaluation, multi-agent development, code generation, and code validation work. It describes capability categories only. No cross-paper performance scores are compared because task sets, metric definitions, evaluators, and test conditions differ.

## Defensible contribution

The codebase implements a specific combination for machine-learning paper-to-code work: session-scoped, page-aware retrieval; requirement-level evidence states and a bounded evidence-gating workflow; modular PyTorch generation with specification annotations; and a local ten-tier structural/numerical testing harness. The Phase 1–5 experiments and Phase 6 component cases provide initial local evidence about this implementation. They do not establish superiority, complete faithfulness, or reliable code-generation performance.

PaperCoder/Paper2Code (Seo et al., ICLR 2026) is directly in the paper-to-ML-code task area and already uses multi-agent planning, analysis, and modular code generation. This means SENTRA-AI must not claim that ML paper-to-code, multi-agent generation, or modular code generation is itself novel. The narrow candidate contribution is the implemented integration of an evidence-state gate with page-provenance retrieval and a PyTorch-oriented local test harness. A claim of novelty for that combination still requires a systematic literature search and a feature-by-feature implementation comparison; this report does not assert priority or uniqueness.

## Claims explicitly not supported

- The inherited cross-paper faithfulness table cannot support comparative conclusions: its metrics are not demonstrably aligned, and several values were not sourced to primary results.
- The inherited 87.5% hallucination reduction, 94.2% syntax pass rate, 91.8% ten-tier pass rate, and 100% traceability claims were not reproduced from the verified local experiment records and are not retained as results in the revised draft.
- No superiority statement is made. Local saved-project test totals vary by paper and system, and the Transformer/SENTRA-AI run 1 historical score remains unreconciled.
- Human correctness/evidence annotations are absent; no human agreement or calibrated faithfulness result is claimed.

## Limitations

The experiments cover a small set of papers, only three repeats, and synthetic test inputs that do not always match generated-model signatures. Chunking is evaluated by retrieval recall only. The guardrail stress test uses truncation as a proxy for missing evidence and produced no halt on the truncated ML trials. New papers have no QA evaluation, and 79 generated-code hyperparameter entries lack a matching paper-text line and require manual review. An actual reviewer letter was not found in the repository; the response matrix therefore maps the supplied revision requirements rather than inventing reviewer comments.

## Submission readiness

This analysis is integrated into the separate [RESEARCH_PAPER_revised.md](../RESEARCH_PAPER_revised.md) draft. The original source Markdown and DOCX are preserved. The DOCX has not been edited, and the replacement figures have not been integrated into a publisher-rendered IEEE PDF. Author verification, human annotations, reviewer-letter mapping, and final IEEE-scale visual inspection remain pending.
