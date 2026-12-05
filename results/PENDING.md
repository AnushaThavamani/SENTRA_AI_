# PENDING experiments

These steps were **not** executed because the configured OpenRouter credential is
rejected with HTTP 401. They are not scientific results and are not encoded as
zeroes anywhere in `results/`.

## Blocker evidence — UPDATED (session 2)

The key was replaced and is now a valid OpenRouter key (`sk-or-...`, 73 chars).
`GET /api/v1/key` returns HTTP 200. The blocker is now **billing**, not the key:

```
OpenRouter openai/gpt-6-luna -> HTTP 402, trying next model
RESULT: None
```

Response body:

```json
{"error":{"message":"Insufficient credits. This account never purchased credits. ... purchase more at https://openrouter.ai/settings/credits","code":402,"metadata":{"limit_source":"openrouter_credits"}}}
```

Account state: `is_free_tier: true`, `total_credits: 0`, `total_usage: 0`,
free-model request allowance `0/50 used`. `.env` sets `OPENROUTER_MODEL=openai/gpt-6-luna`,
which is a **paid** model.

Resolution options (user decision required):

1. Add credits at https://openrouter.ai/settings/credits, then re-run the Step A probe.
2. Switch `OPENROUTER_MODEL` to a `:free` model. This changes the answering model, so
   set 1 must be re-run into the `_rerun` files, and the free tier limit of 50
   requests/day is below what the pending program needs.

Earlier (superseded) blocker: the old key began with `gsk_` and returned HTTP 401.

## Exact commands to run after supplying a valid key

```text
python run_baselines.py --set 2 --out results/baseline_results_set2.csv --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
python run_sentra_eval.py --set 2 --out results/sentra_results_set2.csv --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
python run_sentra_eval.py --top-k 5 --out results/sentra_results_topk5_set1.csv --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
python run_sentra_eval.py --set 2 --top-k 5 --out results/sentra_results_topk5_set2.csv --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
python run_pipeline_eval.py --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf --repeats 3 --out results/pipeline_results_3repeat.csv --tests-out results/pipeline_tests_3repeat.csv
```

Then, for any row with `status`/`answer` equal to `LLM_FAILED`:

```text
python retry_failed.py --src results/baseline_results_set2.csv --out results/baseline_results_set2_retried.csv --set 2
python retry_failed.py --src results/sentra_results_set2.csv --out results/sentra_results_set2_retried.csv --set 2
python retry_failed.py --src results/sentra_results_topk5_set1.csv --out results/sentra_results_topk5_set1_retried.csv --set 1 --top-k 5
python retry_failed.py --src results/sentra_results_topk5_set2.csv --out results/sentra_results_topk5_set2_retried.csv --set 2 --top-k 5
```

Then label the filled files:

```text
python label_results.py --src results/baseline_results_set2_retried.csv --out results/baseline_results_set2_autolabelled.csv --set 2
python label_results.py --src results/sentra_results_set2_retried.csv --out results/sentra_results_set2_autolabelled.csv --set 2
python label_results.py --src results/sentra_results_topk5_set1_retried.csv --out results/sentra_results_topk5_set1_autolabelled.csv --set 1
python label_results.py --src results/sentra_results_topk5_set2_retried.csv --out results/sentra_results_topk5_set2_autolabelled.csv --set 2
```

`make_summary_tables.py` will pick up these file names automatically.

## Pipeline dry-run caveat

`results/pipeline_results_dryrun.csv` contains guardrail `PASS` rows but
`codegen_success=False` and 0 generated files, because every code-generation LLM
call received HTTP 401. `run_pipeline_eval.py` was corrected afterwards to copy
`gen.error_reason` into the `error` column; the dry-run CSV predates that fix, and
`results/dryrun_log.txt` contains the traceback evidence.
