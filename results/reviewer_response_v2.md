# Reviewer response — evidence-controlled draft

## Important scope note

No actual reviewer letter or numbered reviewer comments were located in the local workspace. This document therefore responds to the supplied Phase 1–9 revision requirements only. It must not be sent as a point-by-point referee response until the actual comments are provided and mapped.

## Evidence-based response status

| Requirement area | Evidence and response | Status |
|---|---|---|
| Experimental reporting (Phases 1–5) | Existing CSVs and `check_report4.md` are preserved and summarized in `RESEARCH_PAPER_revised.md`. The Transformer/SENTRA-AI run 1 historical 10/10 versus backup/current 3/10 discrepancy is explicitly unresolved. | Partially supported |
| Four-agent evaluation | Component test cases and evidence are recorded in `agent_evaluation.csv` and `agent_evaluation_summary.md`. The gateway uses deterministic stubs, research/coding tests are mocked/unit-level, and ML results reuse saved projects; denominators are not comparable. | Partially supported |
| Human annotation and agreement | Independent blank annotation sheets are prepared. No human labels exist, so raw agreement, percent agreement, and Cohen's kappa cannot be computed. | Pending human input |
| Figures/tables | Vector figures and screenshots are available; Figure 3 v3 has the corrected per-system mapping. The existing DOCX tables have not been edited, and actual IEEE-scale PDF validation remains outstanding. | Partially supported |
| Related work and novelty | Primary-source records and capability distinctions are listed in `related_work_comparison.csv`; `novelty_analysis.md` narrows the claim and avoids direct metric rankings. | Initial literature comparison; author review required |
| Manuscript integration | An evidence-qualified Markdown revision draft was created as a new file. The original Markdown and DOCX are preserved; the DOCX is not yet revised/typeset. | Draft only |
| Hyperparameter review | All 79 entries without a matching paper-text line are explicitly flagged in `newpapers_hparams_manual_flags.csv`. No unsupported values were filled in. | Pending human verification |
| Retrieval and guardrail caveats | Chunk recall and truncation stress evidence are reported with limits; neither is presented as generation correctness. | Supported within stated scope |

The complete requirement-to-evidence mapping, including open actions, is in `reviewer_to_evidence_matrix.csv`. No response item should be marked complete solely because a script or report exists.

## Required actions before submission

1. Provide the actual reviewer comments and create a point-by-point mapping.
2. Obtain two independent human annotations, then compute correctness and evidence-support agreement separately.
3. Investigate the Transformer/SENTRA-AI run 1 discrepancy and manually inspect the 79 flagged hyperparameter entries.
4. Replace unsupported historical comparative results in the actual IEEE manuscript source; integrate only approved replacement figures and tables.
5. Compile the target IEEE document and inspect it at actual manuscript scale.
