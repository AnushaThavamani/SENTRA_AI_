# Provenance and audit refinement

The interrupted Phase B artifacts remain in their original locations and were not copied, moved, or overwritten. This continuation used them read-only. No Git operation or LLM call was made.

The first AST summary omitted the Transformer constructor's uppercase `N` alias for layer count. The refined extraction in `02_codegen/clean_hparam_check_refined.csv` includes that alias and supersedes the earlier AST tally of 18/30 in `02_codegen/clean_hparam_check.csv`: the refined tally is 21/30. Per-system totals are in `02_codegen/clean_hparam_system_totals.csv`.

The same-project harness differences are listed in `02_codegen/clean_harness_differences.csv`: transformer/run1/SENTRA-AI: 10/10 vs 3/10; transformer/run2/SENTRA-AI: 8/10 vs 3/10.

The initial local-only analysis attempt failed with `ModuleNotFoundError: No module named 'app'` before producing any outputs. The import path was corrected, and the completed analysis and manifest verification are recorded in the code-generation task output. No files outside `results_final/` were intentionally created or modified by this refinement.
