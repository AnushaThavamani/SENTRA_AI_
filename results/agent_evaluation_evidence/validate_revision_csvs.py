"""Write the revision comparison and evidence matrix as well-formed CSV files."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

RELATED_FIELDS = [
    "reference_id",
    "verified_publication",
    "main_capability",
    "evidence_verification_approach",
    "code_generation_capability",
    "code_validation_capability",
    "specific_difference_from_sentra_ai",
    "source_url",
]

RELATED_ROWS = [
    ["R1", "Lewis et al. (2020) Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks; NeurIPS 2020", "Parametric generation conditioned on retrieved non-parametric passages from a dense vector index", "Retriever supplies passages; paper does not define SENTRA-style per-requirement ML specification gate", "General text generation rather than paper-to-ML repository synthesis", "Not a generated-ML-code test harness", "Foundational RAG architecture; SENTRA-AI applies session-local paper retrieval within a paper-to-code workflow and adds a separate evidence guardrail", "https://arxiv.org/abs/2005.11401"],
    ["R2", "White et al. (2023) PaperQA: Retrieval-Augmented Generative Agent for Scientific Research; arXiv:2312.07559", "Scientific literature retrieval and question answering with relevance assessment and cited answers", "Retrieves full-text sources/passages and assesses relevance; scientific QA focus", "No paper-to-code repository generation described in the cited work", "QA benchmark evaluation rather than PyTorch execution tests", "PaperQA targets literature QA; SENTRA-AI targets ML implementation specifications and generated-code testing", "https://arxiv.org/abs/2312.07559"],
    ["R3", "Asai et al. (2024) Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection; ICLR 2024", "Adaptive retrieval and generation with reflection tokens for self-critique", "Learned retrieval/reflection signals assess retrieval/generation relevance and support", "General response generation; not paper-to-code synthesis", "Not an ML repository execution harness", "Self-RAG learns adaptive retrieval/critique; SENTRA-AI uses explicit requirement records, bounded evidence checks, code generation, and local ML tests", "https://arxiv.org/abs/2310.11511"],
    ["R4", "Gao et al. (2023) Enabling Large Language Models to Generate Text with Citations (ALCE); EMNLP 2023", "Benchmark and automatic metrics for answer correctness and citation quality", "Evaluates retrieval-backed answers for citation support and quality", "No specialized ML paper-to-code generation", "Evaluates generated text/citations rather than executing generated ML repositories", "ALCE evaluates citation-bearing answers; SENTRA-AI embeds page provenance in code-generation workflow and tests resulting models", "https://arxiv.org/abs/2305.14627"],
    ["R5", "Es et al. (2024) RAGAS: Automated Evaluation of Retrieval Augmented Generation; EACL 2024", "Reference-free metric framework for multiple RAG dimensions", "Metrics include retrieval-context relevance and generation faithfulness; not a hard per-field compile gate", "No code repository generation", "No PyTorch model execution testing", "RAGAS is an evaluation framework; SENTRA-AI is a paper-to-code pipeline with a local heuristic faithfulness estimate and explicit gate", "https://arxiv.org/abs/2309.15217"],
    ["R6", "Yang et al. (2024) CRAG: Comprehensive RAG Benchmark; NeurIPS 2024 Datasets and Benchmarks", "Large QA benchmark for RAG across domains and question types", "Benchmark evaluates answer quality and hallucination; not an implementation-specification contract", "No code generation", "No generated-ML-code validation", "CRAG is a general RAG benchmark, not a paper-to-code system; do not compare CRAG aggregate scores directly with SENTRA-AI", "https://arxiv.org/abs/2406.04744"],
    ["R7", "Hong et al. (2024) MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework; ICLR 2024", "Multi-agent software problem solving with roles and standardized procedures", "Intermediate review and SOPs; no equivalent ML-paper evidence citation gate claimed here", "Generates software solutions through role-based agents", "Software-engineering task evaluation; not SENTRA's ten local ML-specific tests", "MetaGPT is a generic software collaboration framework; SENTRA-AI specializes in paper-grounded ML code and model-level testing", "https://arxiv.org/abs/2308.00352"],
    ["R8", "Qian et al. (2024) ChatDev: Communicative Agents for Software Development; ACL 2024", "Chat-chain agents participate in software design, coding, and testing", "Communicative dehallucination and multi-turn agent interaction", "Generates software through specialized agents", "Includes software test/debug stages but not SENTRA-AI's specified ten ML model checks", "ChatDev targets software development generally; SENTRA-AI is constrained to ML paper evidence and PyTorch-specific validation", "https://arxiv.org/abs/2307.07924"],
    ["R9", "Chen et al. (2021) Evaluating Large Language Models Trained on Code; arXiv:2107.03374", "Introduces Codex and HumanEval for functional code-generation evaluation", "No paper-evidence verification layer", "Code generation from programming prompts", "Functional unit-test benchmark (HumanEval); not ML architecture validation", "HumanEval evaluates programming problems; SENTRA-AI's tests target paper-generated ML model structures and tensor behavior", "https://arxiv.org/abs/2107.03374"],
    ["R10", "Liu et al. (2023) Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of LLMs for Code Generation (EvalPlus); arXiv:2305.01210", "Strengthens functional-correctness evaluation with expanded test inputs", "No paper-evidence verification layer", "Evaluates LLM-generated code rather than a paper-to-code pipeline", "Automatically augments unit-test coverage for general code; no domain-specific evidence contract", "EvalPlus is complementary code evaluation; SENTRA-AI's claimed difference is the upstream evidence-gated ML paper translation workflow", "https://arxiv.org/abs/2305.01210"],
    ["R11", "Seo et al. (2026) Paper2Code / PaperCoder: Automating Code Generation from Scientific Papers in Machine Learning; ICLR 2026", "Multi-agent planning, analysis, and dependency-aware code generation from ML papers", "Paper-to-code analysis stage; cited abstract does not establish a bounded per-requirement evidence gate identical to SENTRA-AI", "Generates modular operational code repositories", "Model- and human-based evaluation against repositories/PaperBench; not the same ten local tests", "Closest reviewed task overlap; novelty must be narrowed to SENTRA-AI's particular combination and formally tested, not a claim that paper-to-code or multi-agent generation is new", "https://arxiv.org/abs/2504.17192"],
    ["R12", "Yao et al. (2023) ReAct: Synergizing Reasoning and Acting in Language Models; ICLR 2023", "Interleaves reasoning traces and tool actions", "Retrieves external facts through tool interaction; not paper-specific specification verification", "General tool-using task completion", "Task-level success evaluation; not ML-code test suite", "ReAct is a general reasoning/action pattern; SENTRA-AI focuses on verified ML-paper claims and executable model validation", "https://arxiv.org/abs/2210.03629"],
]

MATRIX_FIELDS = [
    "requirement_id",
    "source_scope",
    "requirement_or_comment",
    "evidence_artifact",
    "evidence_result",
    "status",
    "remaining_action",
]

MATRIX_ROWS = [
    ["REV-01", "Supplied revision request", "Report all Phase 1-5 experiments without tuning or rerunning completed experiments", "guardrail_stress.csv; pipeline_results_ragonly.csv; pipeline_tests_ragonly.csv; pipeline_results_newpapers.csv; pipeline_tests_newpapers.csv; chunk_recall.csv; pipeline_tests_retested.csv; check_report4.md", "Existing records preserved; revised draft reports key outcomes and caveats", "PARTIALLY SUPPORTED", "Authors should verify source rows and final reporting before submission"],
    ["REV-02", "Supplied revision request", "Investigate Transformer/SENTRA-AI run 1 test change", "agent_evaluation_evidence/transformer_sentra_run1_harness_diagnostic.csv; pipeline_tests_3repeat.csv; pipeline_tests_retested.csv", "Historical 10/10; backup pre-edit harness and current harness both return 3/10; discrepancy unresolved", "OPEN", "Reconstruct the original run environment and determine why the historical row differs"],
    ["REV-03", "Supplied revision request", "Systematically evaluate Domain Gateway, Research Agent, Coding Agent, and ML Testing Agent", "agent_evaluation.csv; agent_evaluation_summary.md; agent_evaluation_evidence/", "4/4 gateway stub cases; 12/12 research tests; 13/13 coding tests; 85/270 saved-project test rows; denominators are not comparable", "PARTIALLY SUPPORTED", "Add end-to-end/real-input evaluation and report validated outcome definitions"],
    ["REV-04", "Supplied revision request", "Independent answer correctness and evidence-support annotation; calculate kappa if available", "annotation_sheet_annotator1.csv; annotation_sheet_annotator2.csv; annotation_sheet.csv; annotator_agreement_report.md", "No human annotations; paired labels, agreement, percent agreement, and kappa unavailable", "PENDING HUMAN INPUT", "Two independent annotators must complete and lock sheets; then calculate separate agreement statistics"],
    ["REV-05", "Supplied revision request", "Improve figures/tables and inspect at manuscript scale", "figure_quality_report.md; figure_quality_report_v3.md; revised_figures/vector/; revised_figures/screenshots/", "Vector replacements and screenshots created; Figure 3 v3 corrected; original DOCX preserved", "PARTIALLY SUPPORTED", "Insert approved figures, revise unsupported Table II, and inspect publisher-rendered IEEE PDF"],
    ["REV-06", "Supplied revision request", "Compare related work and state actual novelty/limitations", "related_work_comparison.csv; novelty_analysis.md; RESEARCH_PAPER_revised.md", "Primary-source metadata linked; claims narrowed; no cross-study score ranking", "PARTIALLY SUPPORTED", "Author must verify bibliography and complete a broader systematic novelty search"],
    ["REV-07", "Supplied revision request", "Integrate Phases 1-9 into IEEE manuscript and map reviewer comments to evidence", "RESEARCH_PAPER_revised.md; reviewer_response_v2.md; reviewer_to_evidence_matrix.csv", "Evidence-based replacement Markdown draft created; original DOCX unchanged; no reviewer letter found", "PARTIALLY SUPPORTED", "Provide actual reviewer letter; integrate and typeset revisions in the DOCX/IEEE source and confirm exact comment mapping"],
    ["REV-08", "Supplied revision request", "Manually verify all generated-code hyperparameters with no matching paper-text lines", "newpapers_hparams_for_review.csv; newpapers_hparams_manual_flags.csv", "79 entries flagged MANUAL_VERIFICATION_REQUIRED; no values inferred", "PENDING HUMAN INPUT", "Authors must verify each entry against the cited source paper"],
    ["REV-09", "Supplied revision request", "Report chunking changes using retrieval recall only", "chunk_keys.csv; chunk_recall.csv", "Five configurations evaluated; keys verified against extracted text; no answer generation run", "SUPPORTED WITH SCOPE LIMIT", "Do not interpret retrieval recall as answer correctness or code quality"],
    ["REV-10", "Supplied revision request", "Report new-paper evaluation and QA gap", "pipeline_results_newpapers.csv; pipeline_tests_newpapers.csv; newpapers_hparams_manual_flags.csv", "Three paper PDFs verified; code pipeline records exist; no QA evaluation; some paper/system slots halted before generation", "PARTIALLY SUPPORTED", "Do not claim QA performance; manually inspect unmatched hyperparameter entries"],
    ["REV-11", "Supplied revision request", "Report guardrail stress test without tuning", "guardrail_stress.csv; check_report4.md", "No halts in 9 full or 9 truncated ML trials; cooking control rejected in 3/3; truncation is a proxy", "SUPPORTED WITH SCOPE LIMIT", "Do not generalize to all missing-evidence cases or claim robust false-acceptance rates"],
    ["REV-12", "Actual reviewer letter", "Map every original reviewer comment and respond with direct supporting evidence", "No reviewer letter/comment file located in workspace", "Original reviewer comments are unavailable and have not been fabricated", "BLOCKED", "Provide the actual reviewer letter or comments"],
]


def write_csv(path: Path, fields: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        writer.writerows(rows)
    with path.open(encoding="utf-8", newline="") as written:
        parsed = list(csv.reader(written))
    expected = len(fields)
    if any(len(row) != expected for row in parsed):
        raise ValueError(f"CSV has inconsistent row widths: {path}")


def main() -> None:
    write_csv(RESULTS / "related_work_comparison.csv", RELATED_FIELDS, RELATED_ROWS)
    write_csv(RESULTS / "reviewer_to_evidence_matrix.csv", MATRIX_FIELDS, MATRIX_ROWS)
    print(f"related_work_rows={len(RELATED_ROWS)}; matrix_rows={len(MATRIX_ROWS)}")


if __name__ == "__main__":
    main()
