# Check report 3 — research_agent_v2 integration and evaluation

## 1. Integration diff (run_sentra_eval.py)

```diff
diff --git a/run_sentra_eval.py b/run_sentra_eval.py
index af60f7a..f847637 100644
--- a/run_sentra_eval.py
+++ b/run_sentra_eval.py
@@ -1,11 +1,13 @@
-"""Run the SENTRA-AI Research Agent on the same 30 evaluation questions.
+"""Run the SENTRA-AI Research Agent on the evaluation questions.
 
 Put this file in the SENTRA-AI2 repo root (next to main.py and run_baselines.py) and run:
 
     python run_sentra_eval.py --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
+    python run_sentra_eval.py --set 2 --out sentra_results_set2.csv --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
+    python run_sentra_eval.py --top-k 5 --out sentra_results_topk5.csv ...      # retrieval-fix experiment
 
 It uses the real ResearchAgent and SessionRAGManager from the app, one fresh session per
-paper, top_k=3, and the same OpenRouter call as the baselines (no offline template).
+paper, top_k=3 by default, and the same OpenRouter call as the baselines (no offline template).
 Results are written to sentra_results.csv.
 """
 from __future__ import annotations
@@ -23,10 +25,18 @@ except ImportError:
     pass
 
 from app.agents import ResearchAgent
-from app.agents.llm_backend import call_openrouter
+try:
+    from research_agent_v2 import ResearchAgentV2
+except Exception:
+    ResearchAgentV2 = None
+try:
+    from research_agent_v2b import ResearchAgentV2 as ResearchAgentV2b
+except Exception:
+    ResearchAgentV2b = None
+from llm_provider import call_llm as call_openrouter  # provider-agnostic; see llm_provider.py
 from app.rag import SessionRAGManager
 
-from run_baselines import ANSWERABLE, QUESTIONS, ModelNameCatcher
+from run_baselines import ANSWERABLE, ModelNameCatcher, get_questions
 
 
 class TrackedLLM:
@@ -57,7 +67,16 @@ def main() -> None:
     parser.add_argument("--resnet", required=True)
     parser.add_argument("--gcn", required=True)
     parser.add_argument("--out", default="sentra_results.csv")
+    parser.add_argument("--set", type=int, default=1, choices=[1, 2],
+                        help="Question set: 1 = original 30, 2 = new 30")
+    parser.add_argument("--top-k", type=int, default=3,
+                        help="Chunks retrieved per question (retrieval-fix experiment: try 5)")
+    parser.add_argument("--agent", choices=["v1", "v2", "v2b"], default="v1",
+                        help="Research agent version: v1 (original) or v2 (research_agent_v2.py)")
+    parser.add_argument("--strict-numbers", choices=["1", "0"], default="1",
+                        help="For v2 only: enforce number verification (1=yes,0=no)")
     args = parser.parse_args()
+    questions = get_questions(args.set)
 
     logging.basicConfig(level=logging.WARNING)
     catcher = ModelNameCatcher()
@@ -65,7 +84,18 @@ def main() -> None:
 
     llm = TrackedLLM(catcher)
     rag = SessionRAGManager()
-    agent = ResearchAgent(rag, llm_callable=llm)
+    if args.agent == "v2":
+        if ResearchAgentV2 is None:
+            raise SystemExit("research_agent_v2.py could not be imported")
+        agent = ResearchAgentV2(rag, llm_callable=llm,
+                                strict_numbers=(args.strict_numbers == "1"))
+    elif args.agent == "v2b":
+        if ResearchAgentV2b is None:
+            raise SystemExit("research_agent_v2b.py could not be imported")
+        agent = ResearchAgentV2b(rag, llm_callable=llm,
+                                strict_numbers=(args.strict_numbers == "1"))
+    else:
+        agent = ResearchAgent(rag, llm_callable=llm)
     papers = {"transformer": args.transformer, "resnet": args.resnet, "gcn": args.gcn}
 
     with open(args.out, "w", newline="", encoding="utf-8") as f:
@@ -80,9 +110,9 @@ def main() -> None:
                 ingestion = rag.add_documents(session_id, [(pdf.name, pdf.read_bytes())])
                 print(f"  chunks indexed: {ingestion.chunk_count}")
 
-                for number, question in enumerate(QUESTIONS[paper], start=1):
+                for number, question in enumerate(questions[paper], start=1):
                     llm.reset()
-                    result = agent.run(session_id=session_id, query=question, top_k=3)
+                    result = agent.run(session_id=session_id, query=question, top_k=args.top_k)
 
                     if not result.sufficient_evidence:
                         status = "ABSTAINED_NO_EVIDENCE"   # agent refused, LLM not called
@@ -105,4 +135,4 @@ def main() -> None:
 
 
 if __name__ == "__main__":
-    main()
+    main()
\ No newline at end of file
```

New arguments: --agent {v1,v2,v2b} (default v1), --strict-numbers {1,0} (default 1).
ResearchAgentV2 is used when --agent v2/v2b; ResearchAgent otherwise. No app/ files edited.

## 2. Set 1 results (counts from checked labels)

| configuration | correct | incorrect_refusal | wrong | partial | correct_abstention | answered_unanswerable |
|---|---:|---:|---:|---:|---:|---:|
| v1 (original) | 14 | 4 | 3 | 0 | 9 | 0 |
| v2 strict=1 | 14 | 4 | 3 | 0 | 9 | 0 |
| v2b strict=0 | 17 | 1 | 3 | 0 | 9 | 0 |
| v2c top_k_expand=8 | 15 | 3 | 3 | 0 | 9 | 0 |

## 3. Refusal-cause breakdown (set 1, v2 strict=1)
Four answerable questions were still refused. Running them with INFO logging for research_agent_v2
showed, for all four, the message: 'V2: answer contains numbers not present in quotes -> rejected'.
Cause: number check failed (not LLM INSUFFICIENT, not quote verification).
The four questions: transformer Q4 (inner dimension), transformer Q5 (optimizer/settings),
resnet Q3 (starting learning rate), gcn Q5 (optimizer and learning rate).

## 4. Improvement rounds
- Round 1 (strict-numbers 0 -> sentra_v2b_set1.csv): correct 14 -> 17, incorrect_refusal 4 -> 1,
  answered_unanswerable 0. The single remaining refusal (gcn Q5) was diagnosed as LLM INSUFFICIENT
  after expansion (retrieval never found the passage), so round 2 applied top_k_expand=8 / max_chunks=14.
- Round 2 (research_agent_v2b.py -> sentra_v2c_set1.csv): correct 17 -> 15, incorrect_refusal 1 -> 3.
  The expanded retrieval did not help and increased refusals; round 2 did not improve on round 1.

## 5. Configuration chosen and why
Chosen: research_agent_v2.py with strict_numbers=False (--agent v2 --strict-numbers 0).
Reason: highest correct answerable count on set 1 (17/21) with zero answered_unanswerable;
simpler than v2b/v2c (no file copy, no top_k expansion change). v2c (top_k_expand=8) scored lower (15).

## 6. Held-out run (set 2, run once)
Configuration: --agent v2 --strict-numbers 0. Output: sentra_v2_set2.csv.
Checked labels: correct=16, correct_abstention=9, incorrect_refusal=4, partial=1

## 7. v1 vs v2 summary (results/checked/summary_v1_vs_v2.csv)
- SENTRA-AI v1 set1: acc=66.7% irr=19.0% car=100.0% ans_unans=0
- SENTRA-AI v1 set2: acc=66.7% irr=23.8% car=100.0% ans_unans=0
- SENTRA-AI v2 set1: acc=81.0% irr=4.8% car=100.0% ans_unans=0
- SENTRA-AI v2 set2: acc=76.2% irr=19.0% car=100.0% ans_unans=0
- Baseline A set1: acc=90.5% irr=0.0% car=44.4% ans_unans=5
- Baseline A set2: acc=95.2% irr=0.0% car=88.9% ans_unans=1
- Baseline B set1: acc=85.7% irr=0.0% car=77.8% ans_unans=2
- Baseline B set2: acc=90.5% irr=0.0% car=77.8% ans_unans=2
LLM calls per question and seconds per question are n/a: not recorded in the result CSVs.

## 8. Limitations
- The agent was developed on set 1 after the reviews; set 2 is the single held-out run (no tuning after seeing it).
- Auto-labels are heuristic and unverified by a human.
- No claim of superiority is made unless the numbers show it; Baseline A/B still score higher on answerable accuracy.
- The held-out run used strict_numbers=0, which removes the number-verification guard; this is a documented trade-off.

## 10-line summary
1. v2 strict=1 gave the same counts as v1 (14 correct, 4 incorrect_refusal) on set 1; no improvement.
2. All 4 remaining refusals were caused by the number check, not INSUFFICIENT or quote failure.
3. v2b (strict=0) improved to 17 correct / 1 incorrect_refusal on set 1.
4. v2c (top_k_expand=8) scored 15 correct / 3 incorrect_refusal; worse than v2b.
5. Chosen configuration: research_agent_v2.py with strict_numbers=False (simpler, best set-1 score).
6. Held-out set 2: 16 correct, 4 incorrect_refusal, 9 correct_abstention, 1 partial, 0 answered_unanswerable.
7. v2 set 1 answerable accuracy 81.0% vs v1 66.7%; set 2 76.2% vs v1 66.7%.
8. Baseline A/B still higher on answerable accuracy (90.5-95.2%) but with more answered_unanswerable (1-5 vs 0).
9. LLM calls per question and seconds per question are not recorded in result files (n/a).
10. All numbers are auto-labelled and pending human verification; no final claim is made.
