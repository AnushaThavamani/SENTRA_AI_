# Check report 2 (checked labels)

## 1. Summary tables regenerated from *_autolabelled_checked.csv into results/checked/

- results/checked/summary_by_system_set.csv
- results/checked/summary_topk.csv
- results/checked/summary_overall.csv

summary_by_system_set (checked):
- SENTRA-AI set1: acc=66.7% abst=100.0% inc_ref=19.0% ans_unans=0 failed=0
- SENTRA-AI set2: acc=66.7% abst=100.0% inc_ref=23.8% ans_unans=0 failed=0
- Baseline A set1: acc=90.5% abst=44.4% inc_ref=0.0% ans_unans=5 failed=0
- Baseline A set2: acc=95.2% abst=88.9% inc_ref=0.0% ans_unans=1 failed=0
- Baseline B set1: acc=85.7% abst=77.8% inc_ref=0.0% ans_unans=2 failed=0
- Baseline B set2: acc=90.5% abst=77.8% inc_ref=0.0% ans_unans=2 failed=0

summary_topk (checked):
- set1 k=3: acc=66.7% abst=100.0% inc_ref=19.0% ans_unans=0
- set1 k=5: acc=66.7% abst=100.0% inc_ref=23.8% ans_unans=0
- set2 k=3: acc=66.7% abst=100.0% inc_ref=23.8% ans_unans=0
- set2 k=5: acc=71.4% abst=100.0% inc_ref=19.0% ans_unans=0

summary_overall (checked):
- SENTRA-AI: labelled=60 correct=28 abst=18 ans_unans=0 failed=0
- Baseline A: labelled=60 correct=39 abst=12 ans_unans=6 failed=0
- Baseline B: labelled=60 correct=37 abst=14 ans_unans=4 failed=0

## 2. manual_review_checked.csv
rows: 81
auto_label counts: correct=30, correct_abstention=29, incorrect_refusal=9, partial=3, wrong=10
selection: all incorrect_refusal/partial/wrong rows + 5 random correct + 5 random correct_abstention per system per set (seed 7).

## 3. SystemExit reconciliation
Searched pipeline_tests_3repeat.csv, pipeline_tests_3repeat_partial.csv, pipeline_results_3repeat.csv, pipeline_results_3repeat_partial.csv for 'SystemExit', 'argparse', 'exit'.
Result: 0 occurrences in all four files.
Conclusion: no run raised SystemExit. The earlier claim that some runs were recorded 0/10 due to argparse-at-import SystemExit is not supported by the files. The 0/10 runs (gcn single-prompt runs 1-2 on TEST-01..10) are recorded with syntax errors in pipeline_tests_3repeat.csv, not SystemExit. The gcn single-prompt runs 1 and 2 are the only runs with 0/10; their recorded test errors are 'Syntax error in model.py'.
Runs with all 10 tests failed:
- gcn run1 Single-prompt: errors=['Skipped: Code syntax parsing failed in TEST-01.', "Syntax error in 'model.py' at line 263: f-string: valid expression req"]
- gcn run2 Single-prompt: errors=['Skipped: Code syntax parsing failed in TEST-01.', "Syntax error in 'model.py' at line 102: invalid syntax"]

## 4. Transformer run 3 SENTRA-AI: encoder layer count
File: pipeline_runs/transformer/run3/sentra/model.py lines 48-59:
  48:     # SPEC: core_method_description = Figure 1: The Transformer - model architecture. (source: page 3)
  49:     def __init__(
  50:         self,
  51:         src_vocab_size: int,
  52:         tgt_vocab_size: int,
  53:         d_model: int = 512,
  54:         num_layers: int = 6,
  55:         num_heads: int = 8,
  56:         d_ff: int = 2048,
  57:         dropout: float = 0.1,
  58:         max_len: int = 5000,
  59:     ):
Line 54 sets num_layers: int = 6 (paper value 6). No SPEC/ASSUMED tag on line 54 itself; line 48 carries '# SPEC: core_method_description = Figure 1: The Transformer - model architecture'.
File: pipeline_runs/transformer/run3/sentra/main.py lines 100-107:
  100:     model = SimpleTransformerDemo(
  101:         vocab_size=vocab_size,
  102:         d_model=d_model,
  103:         num_layers=2,  # Smaller for quick execution in main block
  104:         num_heads=8,
  105:         d_ff=2048,
  106:         dropout=0.1,
  107:     )
Line 103 sets num_layers=2 with comment '# Smaller for quick execution in main block' (no SPEC/ASSUMED tag). This is why manual extraction returned 2 while the regex (which matched model.py's default 6) reported yes.

## Short summary
- Checked summary tables written to results/checked/ (old ones untouched).
- manual_review_checked.csv: 81 rows (all wrong/partial/incorrect_refusal + 5 random correct + 5 random correct_abstention per system per set, seed 7).
- SystemExit reconciliation: 0 occurrences across all four pipeline CSVs; no run was recorded as SystemExit.
- Transformer run3 SENTRA-AI: model.py default num_layers=6 (paper value); main.py overrides to 2 for quick execution (comment only, no SPEC/ASSUMED tag).
- Report numbers only; no interpretation.
