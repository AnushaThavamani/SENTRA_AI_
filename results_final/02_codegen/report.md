# Code-generation and harness continuation

## Status

Phase B remains incomplete. The interrupted run left 6 project result rows covering 6 of 27 intended project slots. It contains only Transformer run 1 and run 2.

The later Gemini continuation used the model configured in `.env` (`gemini-3.5-flash-lite`) at temperature `0.15`; no credential was printed or requested. It began the missing slots, but Gemini returned HTTP 429 quota exceeded during Transformer run 3 SENTRA-AI code generation. The provider adapter was in its automatic retry delay, so the runner was stopped to avoid launching more work against the quota failure. The call log records 10 request starts, 9 completions, 1 aborted request, and 12 HTTP attempts. No result or test rows were written for that continuation. Only `specs.json` and `run_info.json` were saved in the partial Transformer run 3 SENTRA-AI directory; these are preserved and must not be overwritten. See `phase_b_gemini_status.csv` and `../logs/llm_calls.jsonl`.

Phase C used the saved pre-change tester module on each available saved project and compared pass counts with the current-harness rows already saved for those same projects. The comparison covered 6 projects; 2 pass counts differed. See `clean_tests.csv` and `clean_summary.csv` for the per-test results.

Phase D: the historical Transformer/SENTRA-AI run 1 entry records 10 passing tests. The saved source project has no `specs.json`, so the original specs could not be reconstructed. A current-harness retest without specs recorded 3 passing tests; this does not establish which original condition would reproduce the historical score.

Phase G parsed Python AST defaults, top-level assignments, and call keyword values for projects that exist in the interrupted output. The initial extraction matched 18 of 30 checks; a refined pass that also recognizes the Transformer constructor's `N` layer argument matched 21 of 30. The refined result and per-system totals are in `clean_hparam_check_refined.csv` and `clean_hparam_system_totals.csv`. ResNet and GCN projects were not generated in the interrupted run, so they have no AST checks here.

## Failures and limits

- The first local analysis attempt failed before writing outputs with `ModuleNotFoundError: No module named 'app'`. The retry uses the repository root on the import path; no LLM call was made by either analysis attempt.
- The Gemini continuation stopped after the explicit HTTP 429 quota error. No additional code-generation call was launched after the runner stopped.
- Phase B still has 21 result slots without rows. Transformer run 3 SENTRA-AI has a metadata-only target directory, so that exact run path cannot be retried without violating the no-overwrite rule.
- Phase C only covers projects already saved from the interrupted run; it is not the requested full three-paper comparison.
- Phase D lacks the original run's saved specifications.
- Phase G covers only Transformer run 1 and run 2 projects. No missing projects or values were inferred.
