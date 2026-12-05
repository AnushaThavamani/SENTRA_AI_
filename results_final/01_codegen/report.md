# Clean paper-to-code experiment — dry run

- Paper: `Attention.pdf`; verified title: `Attention Is All You Need`.
- Dry-run project: `single_prompt` run 1; model `gemini-3.5-flash-lite`, temperature `0.15`.
- Code generation success: `False`; error: `RuntimeError: LLM provider returned no response.`
- Current-harness tiers passed: 0/10; tiers not run: 10/10.
- Gemini returned HTTP 429 quota exceeded on all four provider attempts for this request. No code was generated, and no T1–T10 test was executed.
- This is only the requested one-project dry run. The two-run-per-system batch has not started and is pending user approval.
- Passing T1–T10 does not prove faithful reproduction; this study covers one paper and two runs per system when completed.

See `dryrun_projects.csv`, `dryrun_tests.csv`, `dryrun_hparam_check.csv`, and `../logs/llm_calls.jsonl` for the recorded evidence.
