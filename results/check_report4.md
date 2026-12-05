# Check report 4 — experiment continuation

This report audits the existing Phase 1–4 artifacts and records the Phase 5 retest performed in this continuation. No LLM calls were made for Phase 5.

## Phase 1 — Guardrail stress test

`results/guardrail_stress.csv` contains 21 rows. Attempts were 1 per recorded trial.

| Input | Full runs: halted / total | Truncated runs: halted / total | Terminal state | Code generation allowed |
|---|---:|---:|---|---|
| Attention / transformer | 0 / 3 | 0 / 3 | PASS | 3 / 3 in each variant |
| ML / resnet | 0 / 3 | 0 / 3 | PASS | 3 / 3 in each variant |
| semisupervised / gcn | 0 / 3 | 0 / 3 | PASS | 3 / 3 in each variant |
| cooking recipe | 3 / 3 | n/a | DOMAIN_UNSUPPORTED | 0 / 3 |

Each truncated ML PDF has 2 pages. The unrelated cooking PDF also has 2 pages; the existing results contain 3 cooking trials although the request specified one. No truncated ML trial halted. Truncated GCN trials each recorded 4 SUPPORTED specs; the other full/truncated ML trials recorded 5.

## Phase 2 — RAG-only baseline

The existing outputs contain 9 generated runs and 90 individual test records; all 9 generation rows have no recorded runner error.

| Paper | Tests passed | Hyperparameters matched |
|---|---:|---:|
| Transformer | 9 / 30 | 15 / 15 |
| ResNet | 6 / 30 | 12 / 15 |
| GCN | 9 / 30 | 15 / 15 |
| Total | 24 / 90 | 42 / 45 |

Recorded failures: Transformer runs lacked the required `tgt` forward argument; ResNet failed model instantiation (`'int' object is not subscriptable`); GCN runs lacked a required `adj` argument. Downstream tests were consequently skipped where forward execution or instantiation failed. The per-test details are in `pipeline_tests_ragonly.csv`.

## Phase 3 — New papers

All 3 downloaded PDFs have a first-page title matching the requested paper:

| arXiv ID | Paper | Evaluation label | Download/title check |
|---|---|---|---|
| 2010.11929 | An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale | transformer | Downloaded; title matches |
| 1511.06434 | Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks | resnet | Downloaded; title matches |
| 1505.04597 | U-Net: Convolutional Networks for Biomedical Image Segmentation | gcn | Downloaded; title matches |

Existing results contain 27 run rows, 3 repeats per paper/system. The transformer/SENTRA-AI guardrail halted all 3 runs, so no generated code or tests were recorded for those 3 runs. The other 24 combinations generated code.

| Paper | SENTRA-AI tests | Single-prompt tests | RAG-only tests |
|---|---:|---:|---:|
| ViT | Halted 3 / 3; no tests | 9 / 30 | 9 / 30 |
| DCGAN | 9 / 30 | 9 / 30 | 9 / 30 |
| U-Net | 9 / 30 | 6 / 30 | 9 / 30 |
| Total recorded tests | 27 / 90 | 24 / 90 | 27 / 90 |

Across generated projects, 69 / 240 test records passed. Recorded failures include input channel/shape mismatches, missing forward arguments in generated U-Net code, and one GCN-labelled single-prompt syntax error at `model.py` line 133; the detailed per-test errors are in `pipeline_tests_newpapers.csv`. The hyperparameter review file has 138 extracted code-value rows; 79 have no matching paper-text line and remain for manual review. Values were not guessed.

## Phase 4 — Chunking experiment

The existing experiment uses 14 questions per paper (7 per set), 42 verified keys total, and dropped 0 questions. Values below aggregate both sets.

| Chunk size | Overlap | Paper | Questions | Recall@3 | Recall@5 |
|---:|---:|---|---:|---:|---:|
| 500 | 50 | Transformer | 14 | 0.643 | 0.643 |
| 500 | 50 | ResNet | 14 | 0.857 | 0.857 |
| 500 | 50 | GCN | 14 | 0.786 | 0.786 |
| 250 | 50 | Transformer | 14 | 0.857 | 0.929 |
| 250 | 50 | ResNet | 14 | 0.571 | 0.786 |
| 250 | 50 | GCN | 14 | 0.857 | 0.929 |
| 250 | 100 | Transformer | 14 | 0.857 | 0.929 |
| 250 | 100 | ResNet | 14 | 0.857 | 0.857 |
| 250 | 100 | GCN | 14 | 0.714 | 1.000 |
| 800 | 150 | Transformer | 14 | 0.500 | 0.643 |
| 800 | 150 | ResNet | 14 | 0.429 | 0.429 |
| 800 | 150 | GCN | 14 | 0.714 | 0.857 |
| 150 | 50 | Transformer | 14 | 0.857 | 1.000 |
| 150 | 50 | ResNet | 14 | 0.714 | 0.714 |
| 150 | 50 | GCN | 14 | 0.929 | 1.000 |

No generation was run. Per-set values and keys are available in `chunk_recall.csv` and `chunk_keys.csv`.

## Phase 5 — Harness fix and retest

The existing backup is `backup_ml_testing_agent.py`. The allowed harness file had a stray `PY` token after the multi-input helper, preventing import; that token was removed. The existing helper now supplies required extra arguments, using normalized identity-plus-ring adjacency for names containing `adj` and a copy of the first input for other extra parameters. Single-required-input behavior remains on the original input path. Focused test result: 3 / 3 passed.

All 27 saved project directories were retested without LLM calls: 270 test records, 85 passed and 185 failed/skipped. Before values use the existing new-paper test records where present and the existing 3-repeat records for Transformer/SENTRA-AI, whose new-paper runs halted before testing.

| Paper | System | Before | Retested |
|---|---|---:|---:|
| Transformer | SENTRA-AI | 16 / 30 | 9 / 30 |
| Transformer | Single-prompt | 9 / 30 | 9 / 30 |
| Transformer | RAG-only | 9 / 30 | 9 / 30 |
| ResNet | SENTRA-AI | 9 / 30 | 9 / 30 |
| ResNet | Single-prompt | 9 / 30 | 9 / 30 |
| ResNet | RAG-only | 9 / 30 | 9 / 30 |
| GCN | SENTRA-AI | 9 / 30 | 16 / 30 |
| GCN | Single-prompt | 6 / 30 | 6 / 30 |
| GCN | RAG-only | 9 / 30 | 9 / 30 |

ResNet outcomes are unchanged in every system. Transformer Single-prompt and RAG-only are unchanged, but Transformer/SENTRA-AI is not: run 1 tests 4–10 changed from pass to fail. Its forward error reports floating-point input where embedding indices require integer dtype. GCN/SENTRA-AI run 2 tests 4–10 changed from fail to pass. These changes are listed rather than reported as unchanged.

Failure/skip accounting for the retest:

| Test(s) | Failed/skipped records | Recorded reason |
|---|---:|---|
| TEST-01 | 1 | GCN run 1 Single-prompt syntax error at `model.py` line 133 |
| TEST-02–03 | 1 each | Skipped after that syntax failure |
| TEST-04 | 26 | 25 runtime input/forward errors; 1 syntax-blocked |
| TEST-05–06, TEST-08 | 26 each | 25 skipped because forward output was absent; 1 syntax-blocked |
| TEST-07, TEST-09 | 26 each | 25 runtime input/optimizer errors; 1 syntax-blocked |
| TEST-10 | 26 | 25 skipped because sample inputs were absent; 1 syntax-blocked |

Runtime errors include channel/shape mismatches, non-integer embedding indices, tensor rank/unpacking mismatches, missing generated-model arguments, and models without trainable parameters. Individual errors are recorded in `pipeline_tests_retested.csv`.

## Failures, skips, and caveats

- Phase 1: the guardrail passed all full and truncated ML-paper trials; it did not halt on any truncated paper. The cooking trials were all DOMAIN_UNSUPPORTED. The cooking PDF was tested 3 times rather than once in the existing CSV.
- Phase 2: generated code had recorded test failures described above; no generation runner errors were recorded.
- Phase 3: 3 ViT/SENTRA-AI runs halted before code generation; 1 generated GCN-labelled single-prompt project had a syntax error. 79 hyperparameter rows have no matching paper-text line and need manual review.
- Phase 4: no questions were dropped; this measured retrieval recall only.
- Phase 5: 1 generated project had a syntax error; the remaining failures/skips and reasons are counted above and expanded in the test CSV.
- New papers have no QA evaluation.
- The guardrail stress test uses truncation as a proxy for missing evidence.
- The chunking experiment measured retrieval recall only.
- The harness fix changes how multi-input graph models are tested; both before and after counts are reported.
- The configured `llm_provider.py` model name is `gemini-3.5-flash-lite`.

## 10-line summary

1. Phase 1 recorded 21 trials; no truncated ML paper halted the guardrail.
2. The cooking PDF was DOMAIN_UNSUPPORTED in 3 / 3 recorded trials.
3. Phase 2 RAG-only passed 24 / 90 tests across 9 runs.
4. Phase 3 downloaded and title-checked 3 / 3 new papers.
5. Phase 3 produced 69 / 240 passing test records; 3 ViT/SENTRA-AI runs halted.
6. Hyperparameter review contains 138 code-value rows; 79 lack a matching paper-text line.
7. Phase 4 retained 42 keys, dropped 0 questions, and recorded 45 recall rows.
8. Phase 5 retested 27 projects: 85 / 270 tests passed.
9. ResNet outcomes were unchanged; Transformer/SENTRA-AI run 1 changed in tests 4–10.
10. GCN/SENTRA-AI run 2 gained 7 passing tests; no superiority claim is made.
