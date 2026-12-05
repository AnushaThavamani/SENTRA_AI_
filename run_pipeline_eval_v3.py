"""Pipeline eval v2: supports SENTRA-AI, Single-prompt, and RAG-only systems."""
from __future__ import annotations
import argparse, csv, json, time, traceback
from collections import Counter
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.agents import ResearchAgent
from app.agents.code_agent import CodeAgent
from app.guardrails.evidence_guardrail import EvidenceGuardrail
from app.orchestration.workflow import DEFAULT_PAPER_TASK
from app.rag import SessionRAGManager
from app.rag.pdf_processor import PDFProcessor
from app.testing.ml_testing_agent import MLTestingAgent
from llm_provider import call_llm as call_openrouter
import run_pipeline_eval as rpe

def llm(prompt):
    out = call_openrouter(prompt)
    if not out:
        raise RuntimeError("LLM call failed")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transformer", required=True)
    ap.add_argument("--resnet", required=True)
    ap.add_argument("--gcn", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/pipeline_results_orig.csv")
    ap.add_argument("--tests-out", default="results/pipeline_tests_orig_currentharness.csv")
    ap.add_argument("--systems", default="ragonly",
                    help="Comma-separated: sentra,single,ragonly")
    args = ap.parse_args()
    systems = [s.strip() for s in args.systems.split(",")]

    papers = {"transformer": args.transformer, "resnet": args.resnet, "gcn": args.gcn}
    rag = SessionRAGManager()
    tester = MLTestingAgent()
    root = Path("pipeline_runs_orig")

    res_f = open(args.out, "x", newline="", encoding="utf-8")
    tst_f = open(args.tests_out, "x", newline="", encoding="utf-8")
    res = csv.writer(res_f); tst = csv.writer(tst_f)
    res.writerow(["paper","run","system","guardrail_state","guardrail_attempts","spec_status_counts",
                  "codegen_success","files","spec_tags","assumed_tags","deferred_tags",
                  "missing_specs","fully_grounded","tests_passed","tests_total",
                  "hparams_matched","hparams_total","hparam_detail","seconds","error"])
    tst.writerow(["paper","run","system","test_id","name","passed","ms","error"])

    def log_tests(tst, paper, run, system, suite):
        for tr in suite.results:
            tst.writerow([paper, run, system, tr.test_id, tr.name, int(tr.passed), round(tr.execution_time_ms,1), tr.error_message or ""])

    for paper, path in papers.items():
        pdf = Path(path)
        report = PDFProcessor().extract_files([str(pdf)])
        full_text = "\n\n".join(f"[Page {p.page}]\n{p.text}" for p in report.pages)

        for run in range(1, args.repeats+1):
            # SENTRA-AI
            if "sentra" in systems:
                t0 = time.time()
                row = dict(state="", attempts="", counts="", ok="", nfiles="", spec="", assumed="", deferred="",
                           missing="", grounded="", passed="", total="", hp="", hpt="", hpd="", err="")
                session_id = rag.create_session()
                try:
                    rag.add_documents(session_id, [(pdf.name, pdf.read_bytes())])
                    agent = ResearchAgent(rag, llm_callable=llm)
                    gr = EvidenceGuardrail(max_attempts=3).validate(session_id, DEFAULT_PAPER_TASK, agent)
                    row["state"] = str(getattr(gr, "terminal_state", ""))
                    row["attempts"] = getattr(gr, "attempt_count", "")
                    specs = getattr(gr, "grounded_specs", {}) or {}
                    row["counts"] = dict(Counter(str((v or {}).get("status", "?")) for v in specs.values()))
                    out_dir = root / paper / f"run{run}" / "sentra"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "specs.json").write_text(
                        json.dumps(specs, indent=2, default=str), encoding="utf-8"
                    )
                    run_info = {
                        "terminal_state": row["state"],
                        "attempt_count": row["attempts"],
                        "halt_reason": getattr(gr, "reason", None),
                    }
                    (out_dir / "run_info.json").write_text(
                        json.dumps(run_info, indent=2, default=str), encoding="utf-8"
                    )
                    if getattr(gr, "code_generation_allowed", False):
                        gen = CodeAgent(llm_fn=llm).generate_implementation(gr)
                        row["ok"] = gen.success
                        if not gen.success:
                            row["err"] = f"codegen_failed: {gen.error_reason or 'unknown reason'}"
                        row["nfiles"] = len(gen.files)
                        row["spec"] = sum(len(f.spec_citations_found) for f in gen.files)
                        row["assumed"] = sum(len(f.assumptions_found) for f in gen.files)
                        row["deferred"] = sum(len(f.deferred) for f in gen.files)
                        row["missing"] = ", ".join(gen.missing_specs)
                        row["grounded"] = gen.fully_grounded
                        for f in gen.files:
                            (out_dir / f.filename).write_text(f.code, encoding="utf-8")
                        if gen.files:
                            try:
                                suite = tester.run_test_suite(gen.files, specs=specs)
                                row["passed"], row["total"] = suite.passed_count, suite.total_tests
                                log_tests(tst, paper, run, "SENTRA-AI", suite)
                            except Exception as exc:
                                row["passed"], row["total"] = 0, 10
                                row["err"] = ((row["err"]+"; ") if row["err"] else "") + f"test_suite_failed: {type(exc).__name__}: {str(exc)[:200]}"
                            all_code = "\n".join(f.code for f in gen.files)
                            row["hp"], row["hpt"], row["hpd"] = rpe.hyperparameter_match(paper, all_code)
                    else:
                        row["ok"] = "halted_by_guardrail"
                except Exception as exc:
                    row["err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    traceback.print_exc()
                finally:
                    rag.delete_session(session_id)
                res.writerow([paper, run, "SENTRA-AI", row["state"], row["attempts"], row["counts"], row["ok"],
                              row["nfiles"], row["spec"], row["assumed"], row["deferred"], row["missing"],
                              row["grounded"], row["passed"], row["total"], row["hp"], row["hpt"], row["hpd"],
                              round(time.time()-t0,1), row["err"]])
                res_f.flush(); tst_f.flush()
                print(f"[{paper} run{run}] SENTRA-AI: state={row['state']} tests={row['passed']}/{row['total']} err={row['err']}")

            # Single-prompt
            if "single" in systems:
                t0 = time.time()
                b = dict(ok="", nfiles=1, spec="", assumed="", deferred="", passed="", total="", hp="", hpt="", hpd="", err="")
                try:
                    raw = llm(rpe.baseline_prompt(full_text))
                    code = CodeAgent.extract_code_block(raw)
                    out_dir = root / paper / f"run{run}" / "single_prompt"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "model.py").write_text(code, encoding="utf-8")
                    b["spec"], b["assumed"], b["deferred"] = rpe.count_annotations(code)
                    try:
                        suite = tester.run_test_suite({"model.py": code})
                        b["passed"], b["total"] = suite.passed_count, suite.total_tests
                        log_tests(tst, paper, run, "Single-prompt", suite)
                    except Exception as exc:
                        b["passed"], b["total"] = 0, 10
                        b["err"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    b["hp"], b["hpt"], b["hpd"] = rpe.hyperparameter_match(paper, code)
                    b["ok"] = True
                except Exception as exc:
                    b["err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    traceback.print_exc()
                res.writerow([paper, run, "Single-prompt", "n/a", "n/a", "n/a", b["ok"], b["nfiles"], b["spec"],
                              b["assumed"], b["deferred"], "n/a", "n/a", b["passed"], b["total"], b["hp"], b["hpt"],
                              b["hpd"], round(time.time()-t0,1), b["err"]])
                res_f.flush(); tst_f.flush()
                print(f"[{paper} run{run}] Single-prompt: tests={b['passed']}/{b['total']} err={b['err']}")

            # RAG-only
            if "ragonly" in systems:
                t0 = time.time()
                row = dict(ok="", nfiles=0, spec=0, assumed=0, deferred=0, passed=0, total=0, hp=0, hpt=0, hpd="", err="")
                session_id = rag.create_session()
                try:
                    rag.add_documents(session_id, [(pdf.name, pdf.read_bytes())])
                    evidence = rag.retrieve(session_id, DEFAULT_PAPER_TASK, top_k=8)
                    ctx = "\n\n".join(f"[{i+1}] {e.get('text','')}" for i,e in enumerate(evidence))
                    prompt = ("You are an expert ML engineer. Write a single runnable PyTorch file implementing this paper.\n"
                              f"Context:\n{ctx}\n\nTask: {DEFAULT_PAPER_TASK}\n"
                              "Output ONLY a ```python code block.")
                    raw = llm(prompt)
                    code = CodeAgent.extract_code_block(raw)
                    out_dir = root / paper / f"run{run}" / "rag_only"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "model.py").write_text(code, encoding="utf-8")
                    row["spec"], row["assumed"], row["deferred"] = rpe.count_annotations(code)
                    row["nfiles"] = 1
                    row["ok"] = True
                    try:
                        suite = tester.run_test_suite({"model.py": code})
                        row["passed"], row["total"] = suite.passed_count, suite.total_tests
                        log_tests(tst, paper, run, "RAG-only", suite)
                    except Exception as exc:
                        row["passed"], row["total"] = 0, 10
                        row["err"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    row["hp"], row["hpt"], row["hpd"] = rpe.hyperparameter_match(paper, code)
                except Exception as exc:
                    row["err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    traceback.print_exc()
                finally:
                    rag.delete_session(session_id)
                res.writerow([paper, run, "RAG-only", "n/a", "n/a", "n/a", row["ok"], row["nfiles"],
                              row["spec"], row["assumed"], row["deferred"], "n/a", "n/a",
                              row["passed"], row["total"], row["hp"], row["hpt"], row["hpd"],
                              round(time.time()-t0,1), row["err"]])
                res_f.flush(); tst_f.flush()
                print(f"[{paper} run{run}] RAG-only: tests={row['passed']}/{row['total']} err={row['err']}")

    res_f.close(); tst_f.close()
    print(f"\nDone. See {args.out} and {args.tests_out}.")

if __name__ == "__main__":
    main()
PY