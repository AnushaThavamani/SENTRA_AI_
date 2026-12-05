# Pipeline report (auto-generated from pipeline_results_3repeat.csv / pipeline_tests_3repeat.csv)

All values are auto-derived from the run outputs. Hyperparameter matches are an
automatic regex check that needs manual checking before quoting.

## 1. Per paper / system summary

| Paper | System | Runs | Guardrail | Tests passed (mean /10) | Files (mean) | SPEC tags | ASSUMED tags | DEFERRED tags | H-param matches | Mean run time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| transformer | SENTRA-AI | 3 | GuardrailTerminalState.PASS:3 | 5.3/10 | 6.0 | 70 | 29 | 9 | 5/5, 5/5, 5/5 | 74.9 |
| transformer | Single-prompt | 3 | n/a:3 | 3.0/10 | 1.0 | 0 | 0 | 0 | 5/5, 5/5, 5/5 | 11.5 |
| resnet | SENTRA-AI | 3 | GuardrailTerminalState.PASS:3 | 5.3/10 | 4.0 | 51 | 18 | 10 | 5/5, 4/5, 4/5 | 36.4 |
| resnet | Single-prompt | 3 | n/a:3 | 2.0/10 | 1.0 | 0 | 0 | 0 | 4/5, 4/5, 4/5 | 8.0 |
| gcn | SENTRA-AI | 3 | GuardrailTerminalState.PASS:3 | 3.0/10 | 4.0 | 34 | 18 | 7 | 5/5, 5/5, 5/5 | 36.1 |
| gcn | Single-prompt | 3 | n/a:3 | 1.0/10 | 1.0 | 0 | 0 | 0 | 5/5, 5/5, 5/5 | 11.4 |

## 2. Per-test pass/fail (counts over 3 runs)

### transformer — SENTRA-AI

| Test | PASS runs | FAIL runs |
|---|---:|---:|
| TEST-01 | 3 | 0 |
| TEST-02 | 3 | 0 |
| TEST-03 | 3 | 0 |
| TEST-04 | 1 | 2 |
| TEST-05 | 1 | 2 |
| TEST-06 | 1 | 2 |
| TEST-07 | 1 | 2 |
| TEST-08 | 1 | 2 |
| TEST-09 | 1 | 2 |
| TEST-10 | 1 | 2 |

### transformer — Single-prompt

| Test | PASS runs | FAIL runs |
|---|---:|---:|
| TEST-01 | 3 | 0 |
| TEST-02 | 3 | 0 |
| TEST-03 | 3 | 0 |
| TEST-04 | 0 | 3 |
| TEST-05 | 0 | 3 |
| TEST-06 | 0 | 3 |
| TEST-07 | 0 | 3 |
| TEST-08 | 0 | 3 |
| TEST-09 | 0 | 3 |
| TEST-10 | 0 | 3 |

### resnet — SENTRA-AI

| Test | PASS runs | FAIL runs |
|---|---:|---:|
| TEST-01 | 3 | 0 |
| TEST-02 | 3 | 0 |
| TEST-03 | 3 | 0 |
| TEST-04 | 1 | 2 |
| TEST-05 | 1 | 2 |
| TEST-06 | 1 | 2 |
| TEST-07 | 1 | 2 |
| TEST-08 | 1 | 2 |
| TEST-09 | 1 | 2 |
| TEST-10 | 1 | 2 |

### resnet — Single-prompt

| Test | PASS runs | FAIL runs |
|---|---:|---:|
| TEST-01 | 3 | 0 |
| TEST-02 | 3 | 0 |
| TEST-03 | 0 | 3 |
| TEST-04 | 0 | 3 |
| TEST-05 | 0 | 3 |
| TEST-06 | 0 | 3 |
| TEST-07 | 0 | 3 |
| TEST-08 | 0 | 3 |
| TEST-09 | 0 | 3 |
| TEST-10 | 0 | 3 |

### gcn — SENTRA-AI

| Test | PASS runs | FAIL runs |
|---|---:|---:|
| TEST-01 | 3 | 0 |
| TEST-02 | 3 | 0 |
| TEST-03 | 3 | 0 |
| TEST-04 | 0 | 3 |
| TEST-05 | 0 | 3 |
| TEST-06 | 0 | 3 |
| TEST-07 | 0 | 3 |
| TEST-08 | 0 | 3 |
| TEST-09 | 0 | 3 |
| TEST-10 | 0 | 3 |

### gcn — Single-prompt

| Test | PASS runs | FAIL runs |
|---|---:|---:|
| TEST-01 | 1 | 2 |
| TEST-02 | 1 | 2 |
| TEST-03 | 1 | 2 |
| TEST-04 | 0 | 3 |
| TEST-05 | 0 | 3 |
| TEST-06 | 0 | 3 |
| TEST-07 | 0 | 3 |
| TEST-08 | 0 | 3 |
| TEST-09 | 0 | 3 |
| TEST-10 | 0 | 3 |

## 3. Code generation failures

None: every run had codegen_success=True and no recorded error.

## 4. Hyperparameter matching (automatic regex check)

Counts are `matched/total` per run. This is an automatic regex check over the
generated code and needs manual checking before any number is quoted.

## 5. Run-time

Total wall time across all 18 runs: 534.9 s (8.9 min).

## 6. Caveats

- Generated files are written under `pipeline_runs/<paper>/run<N>/<system>/`.
- Some Single-prompt runs (notably GCN run 1 and 2) scored 0/10 because the
  generated module calls `argparse` at import time and crashed the test
  loader; this is recorded as 0/10, not as a code-generation failure.
- Hyperparameter matches are regex-based and require manual verification.
- All labels are auto-labelled, pending human verification.
