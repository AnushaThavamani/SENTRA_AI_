# Systematic evaluation of the four agent components

## Scope and evidence

This evaluation uses the repository's existing unit tests, deterministic injected failure cases, and saved Phase 5 project tests. It does not regenerate code or make LLM/API calls. Domain Gateway cases use a stubbed ResearchAgent; this tests gateway decision branches, not end-to-end classification. Phase 1 `guardrail_stress.csv` is related EvidenceGuardrail evidence and is not counted as Domain Gateway performance.

| Agent | Intended responsibility | Evidence | Cases / denominator | Observed |
|---|---|---|---:|---:|
| Domain Gateway | Classify document/task relevance and reject unsupported domains or requests. | See `agent_evaluation.csv` and evidence directory | 4/4 rows passed | Four deterministic stub cases: positive ML+supported task, unsupported document, relevant document/unsupported task, and downstream exception propagation. |
| Research Agent | Retrieve session-local evidence, answer from it, preserve source/page provenance, abstain on unsupported queries. | See `agent_evaluation.csv` and evidence directory | 12/12 rows passed | Existing unit tests cover provenance, multi-document retrieval, abstention, session isolation, invalid input/session, faithful/partial/hallucinated mock outputs, and LLM fallback. |
| Coding Agent | Generate modular code only when guardrail permits, trace specifications, and surface generation failures. | See `agent_evaluation.csv` and evidence directory | 13/13 rows passed | Existing unit tests cover family detection, manifests, truncation, generation, syntax repair, and import healing; two injected negative/failure cases test guardrail blocking and LLM outage. |
| ML Testing Agent | Run ten local structural/numerical checks on generated projects. | See `agent_evaluation.csv` and evidence directory | 85/270 rows passed | All 27 saved generated projects and their 10 test tiers are reused from Phase 5; no retest was rerun for this phase. |

## Interpretation and limitations

- The CSV contains 299 row-level cases. Domain Gateway: 4/4 deterministic stub scenarios; Research Agent: 12/12 existing unit tests; Coding Agent: 13/13 existing/injected checks; ML Testing Agent: 85/270 saved project test rows.
- These denominators are not comparable: three are component-level deterministic test cases and one is a count of individual model test outcomes across generated projects.
- The 270 ML-testing outcomes are not 270 independent models: they are 27 saved projects × 10 tiers. Several tier failures are downstream skips following incompatible model input shapes/signatures.
- The Phase 5 Transformer/SENTRA-AI run 1 discrepancy was investigated. Its historical row is 10/10, but both the preserved pre-edit harness and current harness return 3/10 on the saved project. This discrepancy is unresolved; historical run score is not treated as a valid comparator. See `agent_evaluation_evidence/transformer_sentra_run1_harness_diagnostic.csv`.
- The existing Phase 5 test outcomes show ResNet unchanged, Transformer/SENTRA-AI run 1 not unchanged, and GCN/SENTRA-AI run 2 gaining seven passes. These are execution test outcomes, not proof of implementation correctness.
- Unit tests do not establish production accuracy, external-validity, or performance against human annotations. Human annotation remains pending.
