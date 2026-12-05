# SENTRA-AI revision evidence report (Phases 1–9)

This report consolidates preserved Phase 1–5 experiment records with the Phase 6–9 work and the manuscript/reviewer-response integration status. No Git operations were performed. Original experiment CSVs, source Markdown, and source DOCX were preserved. The replacement manuscript is a separate Markdown draft; the IEEE DOCX has not been modified.

## Phase results

| Phase | Evidence and computed outcome | Status / caveat |
|---|---|---|
| 1. Guardrail stress test | `guardrail_stress.csv`: 21 rows. Nine full-paper ML runs and nine truncated-paper ML runs all ended `PASS` and allowed code generation. The cooking PDF was rejected in 3/3 trials. | Completed without tuning. The request called for one cooking run, but the saved CSV contains three; this deviation is reported rather than silently discarded. Truncation is only a proxy for missing evidence. |
| 2. RAG-only baseline | `pipeline_results_ragonly.csv`: 9 runs; `pipeline_tests_ragonly.csv`: 90 test rows, 24 passed. | Completed. Not comparable to an answer-correctness score. |
| 3. Additional papers | Three PDFs (ViT, DCGAN, U-Net) were downloaded and title-checked. Saved pipeline results contain 27 rows and 240 test rows, 69 passed. | Code-pipeline evaluation only; no QA evaluation. The three ViT/SENTRA-AI slots halted before generation. 79 extracted hyperparameter entries lack a matching paper-text line and remain flagged for manual verification. |
| 4. Chunking | `chunk_recall.csv`: 45 rows for five configurations and three papers; `chunk_keys.csv`: 42 kept keys, zero dropped questions. Baseline (500,50) recall@3/@5: Transformer 0.643/0.643; ResNet 0.857/0.857; GCN 0.786/0.786. | Retrieval recall only; no generation or answer correctness measured. |
| 5. Harness fix/retest | `pipeline_tests_retested.csv`: 270 tier rows, 85 passed. Historical totals were SENTRA-AI 41/90, Single-prompt 18/90, RAG-only 24/90; retested totals are 34/90, 24/90, 27/90. | Transformer/SENTRA-AI run 1 is unresolved: historical 10/10; both preserved pre-edit and current harness return 3/10 on the saved project. Do not describe Transformer as unchanged. |
| 6. Four-agent evaluation | `agent_evaluation.csv`: 299 rows. Domain Gateway 4/4 deterministic stub cases; Research Agent 12/12 existing unit tests; Coding Agent 13/13 existing/injected checks; ML Testing Agent reuses 85/270 Phase 5 test rows. | Completed as initial component evaluation. Denominators and evidence types differ; saved projects are not independent models. No LLM calls were made for this phase. |
| 7. Annotator agreement | Two independently shuffled blank annotation sheets were prepared for 180 records. | Pending human input. Paired labels, raw agreement, percent agreement, and Cohen's kappa are not computable. No annotations were generated. |
| 8. Figure/table quality | Three replacement vector PDFs and three screenshots are present under `revised_figures/`; Figure 3 v3 was corrected against stored/retested CSV labels. | Figure replacements are not inserted into the source DOCX. Table II data needs replacement/author review; final IEEE-rendered scale review is pending. |
| 9. Related work/novelty | `related_work_comparison.csv` contains 12 cited works; `novelty_analysis.md` bounds claims and documents limitations. | Initial literature comparison, not a systematic proof of priority or uniqueness. Cross-study scores are not compared. |

## Manuscript integration and reviewer mapping

- `RESEARCH_PAPER_revised.md` is a new evidence-qualified revision draft. It removes the unsupported comparative tables/claims from the Markdown draft, reports actual local counts and limitations, and corrects the false illustrative 10/10 testing display. The source `RESEARCH_PAPER.md` remains unchanged.
- `reviewer_to_evidence_matrix.csv` maps the supplied revision requirements to evidence and statuses. No actual reviewer letter/comment file was found, so authentic point-by-point referee responses remain blocked.
- `reviewer_response_v2.md` explicitly labels itself a draft based on supplied requirements, not a response to an unseen referee letter.
- `SENTRA-AI_IConSECPT-2026.docx` remains unchanged. LibreOffice/Word rendering was unavailable; the Markdown draft and vector figures still require author review, DOCX/IEEE-template integration, and final PDF inspection.

## Unresolved, failed, or pending items

1. Transformer/SENTRA-AI run 1: historical 10/10 conflicts with reproducible 3/10 under both old and current harnesses; cause unresolved.
2. The cooking-control PDF was run three times although the request specified one run.
3. Three ViT/SENTRA-AI new-paper slots halted before generation; no QA evaluation was run on new papers.
4. The Phase 1 guardrail accepted all nine truncated ML inputs; this is a stress-test observation, not proof of broad guardrail failure or success.
5. Seventy-nine new-paper hyperparameter entries have no matching paper-text line; all are flagged `MANUAL_VERIFICATION_REQUIRED`.
6. Human annotation and inter-annotator agreement are pending; no kappa or human correctness result exists.
7. Agent evaluation evidence types are mixed and denominators are not comparable.
8. Figure/table replacements and manuscript revision are not yet integrated into a rendered IEEE DOCX/PDF; final visual inspection is pending.
9. No actual reviewer letter was available; authentic comment-level responses cannot be completed.

## Ten-line summary

1. Phase 1 recorded 9/9 full and 9/9 truncated ML inputs as guardrail passes; cooking was rejected 3/3.
2. Phase 2 RAG-only saved tests passed 24/90 tier rows.
3. Phase 3 verified three new-paper PDFs; generated-code tests passed 69/240 rows, with no QA evaluation.
4. Phase 4 retained 42 keys across 45 recall rows; baseline recall varied by paper.
5. Phase 5 retest passed 85/270 tier rows; Transformer/SENTRA-AI run 1 remains 10/10 historical versus reproducible 3/10.
6. Phase 6 evaluated four components with 4/4, 12/12, 13/13, and 85/270 outcomes on non-comparable evidence.
7. Phase 7 is pending two independent human annotations; Cohen's kappa is unavailable.
8. Phase 8 created three vector replacements and screenshots; DOCX/table integration and IEEE-scale review remain pending.
9. Phase 9 compares 12 cited works and makes no cross-paper performance or priority claim.
10. A new Markdown manuscript draft and requirement-to-evidence matrix exist; actual reviewer comments and DOCX integration are still required.
