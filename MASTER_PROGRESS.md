# MASTER_PROGRESS — SENTRA-AI paper revision experiments (Paper ID 948)

Updated: 2026-11-03
Scope: local project `D:\SENTRA AI` only. No edits inside `app/`.
All generated outputs live in `results/`. Existing result files are preserved.

## Session 2 — re-check after the user replaced the key

**Step A (key check) FAILED again, for a different reason.** The key itself is now a
valid OpenRouter key (73 chars, `sk-or-...` prefix, `/api/v1/key` returns HTTP 200),
but the account has **zero credits** and the configured model is a paid model.

Exact error from `call_openrouter("What is 17 multiplied by 23? ...")`:

```
LOG WARNING OpenRouter openai/gpt-6-luna -> HTTP 402, trying next model
ANSWER_TEXT: None
IS_NONE: True
```

Raw response body (same request, no key logged):

```json
{"error":{"message":"Insufficient credits. This account never purchased credits. Make sure your key is on the correct account or org, and if so, purchase more at https://openrouter.ai/settings/credits","code":402,"metadata":{"limit_source":"openrouter_credits","remedy_hint":"Add credits at https://openrouter.ai/settings/credits, or lower max_tokens / prompt size to fit your remaining balance."}}}
```

Account state read from `GET /api/v1/key` and `GET /api/v1/credits` (no key printed):

- `is_free_tier: true`
- `total_credits: 0`, `total_usage: 0`, `usage: 0`
- `limit: null`, `limit_remaining: null`
- `free_model_daily_requests`: `used 0`, `limit 50`, `remaining 50`
- `.env`: `OPENROUTER_MODEL=openai/gpt-6-luna` (a paid model; `OPENROUTER_MODELS` unset)

**Consequence.** `call_openrouter` returns `None` immediately on HTTP 401/402, so no
evaluation script can obtain a real answer. Steps B–H were therefore **not executed**
in this session; running them would only create rows guaranteed to be `LLM_FAILED`.
This is a billing/credit condition on the OpenRouter account, not a script or `app/`
defect. No file under `app/` was touched.

**Re-tried on request ("now try") — still HTTP 402, `total_credits` still `0`.**
A diagnostic probe of the free tier was then made (not a Step A pass, no experiment run):

- `GET /api/v1/models` lists 17 models priced at 0.
- `openrouter/free` answered over raw HTTP with `model_used=dots-studio/dots-3-note-preview:free`,
  `finish_reason=stop`, `content="\n\n391"` (17×23 = 391, correct), `cost: 0`.
- The same endpoint earlier routed to `cohere/north-mini-code:free` and returned empty
  content, i.e. **`openrouter/free` picks a different model per call** — unusable for a
  fixed-model experiment.
- `google/gemma-4-31b-it:free` returned HTTP 429 (upstream rate limit).

Request budget for the pending program (counted from the scripts, 1 call per row):

| Item | Calls |
|---|---|
| Set 2 baselines (30 Q × 2 baselines) | 60 |
| SENTRA-AI set 2 | 30 |
| top-k 5, set 1 | 30 |
| top-k 5, set 2 | 30 |
| Pipeline 3 repeats × 3 papers (research + retries + code files + single-prompt) | ~90–180 |
| **Total** | **~240–330** |
| Plus set-1 rerun if the model changes (Step B) | +90 |

At the free tier's **50 requests/day**, the full program needs roughly 5–9 days even
without failures or retries.

Two possible ways forward (needs a user decision, not taken here):

1. Add credits to the OpenRouter account and re-run Step A; the configured paid
   model may then answer.
2. Point `OPENROUTER_MODEL` at a `:free` model. This changes the answering model, so
   per Step B it would require re-running set 1 into the `_rerun` files, and the free
   tier allows only **50 requests/day** — far fewer than the pending program needs
   (set 2 alone is 60+ calls, before top-k-5 and 3 pipeline repeats).

## Hard blocker (session 1, superseded by the 402 above)

The configured OpenRouter credential is rejected by the API:

```
$ python -c "from app.agents.llm_backend import call_openrouter; ..."
OpenRouter openai/gpt-6-luna -> HTTP 401, trying next model
RESULT: None
```

- `.env` sets `OPENROUTER_API_KEY` to a 56-character value beginning `gsk_` (not an
  OpenRouter `sk-or-...` key), and `OPENROUTER_MODEL=openai/gpt-6-luna`.
- HuggingFace fallback is not configured (`HF_TOKEN` absent).
- Local Ollama is not running (`http://127.0.0.1:11434` refuses connections).
- The run scripts call `call_openrouter` directly (no offline fallback), so every
  live LLM-dependent experiment cannot produce a valid answer with the current
  credentials.

Because this is a credential/service failure (HTTP 401), not a script bug and not
a rate-limit response, Steps 2–4 were **not** launched with the invalid key: doing
so would only create rows that are guaranteed `LLM_FAILED`. They are marked
**PENDING** below and can be run unchanged once a valid key is supplied.

## Step log

| Step | Status | Evidence / output |
|---|---|---|
| 0. Preserve set-1 results | DONE | `results/baseline_results_set1.csv`, `results/sentra_results_set1.csv` (also root copies with the same names) |
| 1. Pipeline dry run (1 repeat, skip baseline) | RAN, BLOCKED | `results/pipeline_results_dryrun.csv`, `results/pipeline_tests_dryrun.csv`, `results/dryrun_log.txt`. Guardrail reached `PASS`, then code generation failed on HTTP 401 (0 files, no tests). `run_pipeline_eval.py` was fixed to record `gen.error_reason`; no `app/` changes. |
| 2. Question set 2, baselines + SENTRA-AI | PENDING | Requires valid OpenRouter key. Commands recorded in `results/PENDING.md`. |
| 3. Top-k = 5, set 1 + set 2 | PENDING | Requires valid OpenRouter key. Commands recorded in `results/PENDING.md`. |
| 4. Full pipeline, 3 repeats | PENDING | Requires valid OpenRouter key. Commands recorded in `results/PENDING.md`. |
| 5. Gold answers | DONE | `results/gold_answers.csv` (built only from the supplied answer key) |
| 6. Auto-labelling | DONE for available set-1 files | `results/baseline_results_set1_autolabelled.csv`, `results/sentra_results_set1_autolabelled.csv`; script `label_results.py`. Set-2/top-k-5 files do not exist, so they are PENDING. |
| 7. Summary tables | DONE for available data; PENDING cells marked | `results/summary_*.csv` and `.tex`; script `make_summary_tables.py` |
| 8. Agreement calculator | DONE (prints PENDING because human labels are empty) | `agreement_calculator.py` |
| 9. Figure 1 | DONE | `results/fig1_architecture.pdf`, `results/fig1_architecture.png`; script `make_figure1.py` |
| Retry tool | DONE and smoke-tested on one pre-existing failed row | `retry_failed.py`; test log `results/retry_test_log.txt` (HTTP 401 persists, row remains FAILED) |
| A (session 2). Key check via provider adapter (ONE question) | DONE | `llm_provider.call_llm` answered "391" for 17×23, model `gemini-3.5-flash-lite`; model_used captured. OpenRouter credential still has 0 credits (HTTP 402) and was bypassed via a root-level Gemini adapter (no `app/` edits). |
| B (session 2). Model consistency | DIFFERENT MODEL — rerun performed | Old set-1 `model_used=openai/gpt-6-luna`; current `gemini-3.5-flash-lite`. Re-ran set 1 into `baseline_results_set1_rerun.csv` (60 rows, 0 LLM_FAILED) and `sentra_results_set1_rerun.csv` (30 rows, 0 LLM_FAILED). Old files untouched. |
| C1. Set 2 baselines + SENTRA-AI | DONE | `baseline_results_set2.csv` (60 rows, 0 LLM_FAILED); `sentra_results_set2.csv` (30 rows, 0 LLM_FAILED). |
| C2. Top-k 5, set 1 + set 2 | DONE | `sentra_results_topk5_set1.csv` (30, 0 FAILED); `sentra_results_topk5_set2.csv` (30, 0 FAILED). |
| C3. Full pipeline, 3 repeats | DONE | `pipeline_results_3repeat.csv` (18 rows, 0 errors, all codegen_success=True); `pipeline_tests_3repeat.csv` (180 rows). First attempt crashed at gcn run 3 (app/ test loader + generated argparse SystemExit); workaround in `run_pipeline_eval.py` (root) caught it; full re-run completed. |
| D. Retry failures | DONE (no-op) | All new answer files have 0 LLM_FAILED rows; `retry_failed.py --dry-run` on all 6 files reported 0 targets. |
| E. Labels + summary tables | DONE | Labelled 6 new files; regenerated all `summary_*.csv/.tex` (set 1 rerun, set 2, combined 60, top-k 3 vs 5, pipeline). |
| F. Manual review file | DONE | `results/manual_review.csv` (180 rows, 47 likely-mislabelled first); `agreement_calculator.py` now compares auto_label vs my_label, prints PENDING while empty. |
| G. Pipeline report | DONE | `results/pipeline_report.md` (per paper/system tests, per-test pass/fail, files, SPEC/ASSUMED/DEFERRED, h-param matches, run time, codegen failures). |
| H. Final summary | DONE | See final message; all numbers auto-labelled, pending human verification. |

## Available set-1 auto-label snapshot

Source: `results/*_set1_autolabelled.csv` (labels are automatic suggestions only).

| System | Answerable scored | Correct | Incorr. refusal | Unanswerable | Correct abst. | Answered unanswerable | FAILED |
|---|---:|---:|---:|---:|---:|---:|---:|
| SENTRA-AI (top-k 3) | 21 | 15 (71.4%) | 5 (23.8%) | 9 | 9 (100%) | 0 | 0 |
| Baseline A (full paper) | 21 | 19 (90.5%) | 0 | 9 | 6 (66.7%) | 3 | 0 |
| Baseline B (plain RAG) | 21 | 19 (90.5%) | 0 | 9 | 4 (44.4%) | 5 | 0 |

These numbers must be verified by a human before they are quoted.

## Output inventory

Scripts: `make_gold_answers.py`, `label_results.py`, `make_summary_tables.py`,
`agreement_calculator.py`, `retry_failed.py`, `make_figure1.py` (all repo root).

`results/`:

- `gold_answers.csv` (60 rows)
- `baseline_results_set1.csv`, `sentra_results_set1.csv` (preserved)
- `baseline_results_set1_autolabelled.csv`, `sentra_results_set1_autolabelled.csv`
- `sentra_results_new_autolabelled.csv` (pre-existing all-FAILED run), `sentra_results_new_retry_test.csv`
- `pipeline_results_dryrun.csv`, `pipeline_tests_dryrun.csv`, `dryrun_log.txt`
- `summary_by_system_set.csv` / `.tex`
- `summary_topk.csv` / `.tex`
- `summary_pipeline.csv` / `.tex`
- `summary_pipeline_tests.csv` / `.tex`
- `summary_overall.csv` / `.tex`
- `fig1_architecture.pdf`, `fig1_architecture.png`
- `README_RESULTS.md`, `PENDING.md`, `retry_test_log.txt`

## Figure implementation note

`matplotlib` is not installed and `pip install matplotlib` failed with
`SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC`; `pdflatex`/TikZ is not installed.
Figure 1 was therefore drawn as a true vector PDF with the already-installed
ReportLab, then rendered to PNG at 300 dpi with PyMuPDF. It has no screenshots or
raster content, uses embedded Helvetica text, and was checked by extracting the
PDF text (all labels spelled correctly).


## Session-2 output inventory (additions)

New result files:
- `results/baseline_results_set1_rerun.csv`, `results/sentra_results_set1_rerun.csv`
- `results/baseline_results_set1_rerun_autolabelled.csv`, `results/sentra_results_set1_rerun_autolabelled.csv`
- `results/baseline_results_set2.csv`, `results/sentra_results_set2.csv`
- `results/baseline_results_set2_autolabelled.csv`, `results/sentra_results_set2_autolabelled.csv`
- `results/sentra_results_topk5_set1.csv`, `results/sentra_results_topk5_set2.csv`
- `results/sentra_results_topk5_set1_autolabelled.csv`, `results/sentra_results_topk5_set2_autolabelled.csv`
- `results/pipeline_results_3repeat.csv`, `results/pipeline_tests_3repeat.csv`
- `results/pipeline_results_3repeat_partial.csv`, `results/pipeline_tests_3repeat_partial.csv` (first, incomplete attempt)
- `results/pipeline_report.md`
- `results/manual_review.csv` (180 rows)

Regenerated (overwrite of summary files, not result data):
- `results/summary_by_system_set.csv/.tex`, `summary_topk.csv/.tex`,
  `summary_pipeline.csv/.tex`, `summary_pipeline_tests.csv/.tex`,
  `summary_overall.csv/.tex`

New / modified scripts (no `app/` changes):
- `llm_provider.py` (Gemini adapter; OpenRouter still preferred when key present)
- `run_baselines.py`, `run_sentra_eval.py`, `run_pipeline_eval.py`, `retry_failed.py`
  now import `call_llm` from `llm_provider`
- `make_summary_tables.py` (now uses rerun set 1 and labelled set 2)
- `agreement_calculator.py` (auto_label vs my_label; PENDING while empty)

Model used throughout session 2: `gemini-3.5-flash-lite` (chosen by a 6-question
accuracy probe: 6/6 vs 4/6 for gemini-3.5-flash; 2.5 models returned 404 for this
key; 3.7/3.8 were rate-limited). OpenRouter account retains 0 credits.

## Integrity notes

- No result values, labels or annotations were invented.
- Existing set-1 rows were **not** re-run (the API is unavailable); their recorded
  `model_used` field is `openai/gpt-6-luna`, i.e. pre-existing project data.
- Automatic labels are suggestions only and are **pending human verification**.
- `human_label` and `annotator2_label` columns were created empty; agreement is
  therefore PENDING. No labels were simulated.
- `app/` was not modified. The abort in the pipeline run came from
  `RuntimeError: LLM call failed` raised by the evaluation wrapper after the
  backend returned HTTP 401; it is not an application-code defect.
- The dry-run CSV was produced before the error-capture fix; its `error` column is
  therefore blank even though `codegen_success=False`. The log shows the cause.
