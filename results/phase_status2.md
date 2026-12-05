# Phase status 2

## Phase A — Preserve new-paper projects

Status: COMPLETE.

Copied 24 identifiable project folders (42 files) from `pipeline_runs/` to `pipeline_runs_newpapers/` without moving or modifying source files:

- ViT: Transformer `run1`–`run3`, `rag_only` and `single_prompt` (6 folders, 6 files).
- DCGAN: ResNet `run1`–`run3`, all three systems (9 folders, 18 files).
- U-Net: GCN `run1`–`run3`, all three systems (9 folders, 18 files).

Transformer `sentra` folders for runs 1–3 were inspected but not copied: their Python files did not contain ViT-identifying class or import names. The folders remain unidentified as new-paper projects; the ViT SENTRA-AI runs may have halted before generating code.

## Phase B — Clean original-paper rerun

Status: IN PROGRESS.

Created `run_pipeline_eval_v3.py` as a separate copy of the v2 runner. Its generated-project root is `pipeline_runs_orig/`; both result files use exclusive-create mode to prevent overwrites. For SENTRA-AI runs it writes `specs.json` and `run_info.json` (terminal state, attempt count, and guardrail reason) into the run's `sentra/` folder. This phase invokes the configured LLM through the existing provider.

## Phase C — Same-project harness comparison

Status: NOT STARTED.

## Phase D — Transformer run 1 anomaly

Status: NOT STARTED.

## Phase E — ViT halt reasons

Status: NOT STARTED.

## Phase F — Rules-vs-LLM annotator agreement

Status: NOT STARTED. The requested `*_LABELED_by_claude.xlsx` files were not present in the initial results-folder listing; blinded and master workbooks were present. They will be checked against the exact required filenames before this phase is finalized.

## Phase G — Original-paper hyperparameter verification

Status: NOT STARTED.
