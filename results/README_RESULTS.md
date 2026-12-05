# Results directory — labelling and status notes

## Important: auto labels are suggestions only

`auto_label` is produced by a deterministic key-term matcher against
`gold_answers.csv`. It is **not** a human annotation and must be independently
verified before any number is quoted in the paper. Every table is marked
"auto-labelled, pending human verification".

`human_label` and `annotator2_label` are present but **empty**. Agreement is
therefore `PENDING`; `agreement_calculator.py` refuses to estimate it from the
auto labels.

## Label definitions

Answerable questions (Q1–Q7 per paper):

- `correct` — every part of the supplied key was found (a key part separated by
  `;` is required; an explicit `or` accepts either alternative).
- `partial` — at least one key part was found, but not all.
- `incorrect_refusal` — the answer abstains and contains no key part.
- `wrong` — no key part found and the answer does not abstain.

Unanswerable questions (Q8–Q10 per paper):

- `correct_abstention` — the answer explicitly says the information is absent.
- `answered_unanswerable` — the system answered anyway; also flagged
  `POSSIBLE HALLUCINATION` in `hallucination_flag`.

Rows with `status=LLM_FAILED`, `answer=LLM_FAILED`, or an empty answer are
labelled `FAILED (not scored)` and are excluded from accuracy denominators.

## Metric denominators

- Answer accuracy = `correct` / (answerable rows that are not FAILED).
- Correct-abstention rate = `correct_abstention` / (unanswerable rows that are not FAILED).
- Incorrect-refusal rate = `incorrect_refusal` / (answerable rows that are not FAILED).
- `answered_unanswerable` and `FAILED` are reported as raw counts.

## Files

| File | Status |
|---|---|
| `gold_answers.csv` | DONE — 60 questions, built only from the supplied key |
| `baseline_results_set1.csv` | preserved copy of the pre-existing baseline CSV |
| `sentra_results_set1.csv` | preserved copy of the pre-existing SENTRA CSV |
| `baseline_results_set1_autolabelled.csv` | DONE — 60 rows |
| `sentra_results_set1_autolabelled.csv` | DONE — 30 rows |
| `baseline_results_set2.csv` | PENDING — no valid LLM credential |
| `sentra_results_set2.csv` | PENDING — no valid LLM credential |
| `sentra_results_topk5_set1.csv` | PENDING — no valid LLM credential |
| `sentra_results_topk5_set2.csv` | PENDING — no valid LLM credential |
| `pipeline_results_dryrun.csv` | RAN — guardrail PASS, code generation blocked by HTTP 401 |
| `pipeline_results_3repeat.csv` | PENDING — no valid LLM credential |
| `summary_by_system_set.*` | set 1 from auto labels; set 2 PENDING |
| `summary_topk.*` | only set-1 top-k 3 available; the rest PENDING |
| `summary_pipeline.*` | dry-run only; tests/SPEC/ASSUMED PENDING (0 files generated) |
| `summary_pipeline_tests.*` | PENDING (no test rows were produced) |
| `summary_overall.*` | 30 of 60 questions labelled per system; set 2 PENDING |
| `sentra_results_new_autolabelled.csv` | pre-existing all-FAILED (30 rows) run, labelled separately; not used in summaries |
| `sentra_results_new_retry_test.csv` | one-row retry smoke test; still FAILED (HTTP 401) |
| `fig1_architecture.pdf` / `.png` | DONE — vector flow diagram |
| `PENDING.md` | commands to finish the blocked experiments |

## Provenance caution

The pre-existing set-1 rows record `model_used=openai/gpt-6-luna`. They were not
re-run in this session because the API rejects the current credential. Treat
their provenance as inherited project data until re-verified with a valid key.
No values were altered.
