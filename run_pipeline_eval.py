"""Evaluate Agents 2 (guardrail), 3 (code) and 4 (testing) on full paper-to-code runs,
and compare with a single-prompt "implement this paper" baseline run through the SAME 10 tests.

Put this file in the repo root (next to main.py) and run:

    python run_pipeline_eval.py --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf --repeats 3

Outputs
    pipeline_results.csv : one row per (paper, run, system)
    pipeline_tests.csv   : one row per test (TEST-01..10) per (paper, run, system)
    pipeline_runs/<paper>/run<k>/<system>/...  generated code files

Both systems use the same LLM (OpenRouter by default, as in the paper) so the only difference
is the pipeline. NOTE: written against the interfaces in code_agent.py, ml_testing_agent.py and
workflow.py. It has not been run against your API keys: do one dry run with --repeats 1 first.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
import traceback
from collections import Counter
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.agents import ResearchAgent
from app.agents.code_agent import CodeAgent
from llm_provider import call_llm as call_openrouter  # provider-agnostic; see llm_provider.py
from app.guardrails.evidence_guardrail import EvidenceGuardrail
from app.orchestration.workflow import DEFAULT_PAPER_TASK
from app.rag import SessionRAGManager
from app.rag.pdf_processor import PDFProcessor
from app.testing.ml_testing_agent import MLTestingAgent


def llm(prompt: str) -> str:
    out = call_openrouter(prompt)
    if not out:
        raise RuntimeError("LLM call failed")
    return out


# ---- Expected hyperparameters per paper (draft: verify against the PDFs) -----------------
# (label, regex for the name, regex for the value). A hit = name and value within 40 chars.
EXPECTED = {
    "transformer": [
        ("encoder layers = 6", r"(num_layers|n_layers|N_layers|\bN\b|layers)", r"\b6\b"),
        ("d_model = 512", r"d_model", r"\b512\b"),
        ("heads = 8", r"(num_heads|n_heads|heads|h\b)", r"\b8\b"),
        ("d_ff = 2048", r"(d_ff|dim_feedforward|ffn)", r"\b2048\b"),
        ("dropout = 0.1", r"dropout", r"\b0?\.1\b"),
    ],
    "resnet": [
        ("momentum = 0.9", r"momentum", r"\b0?\.9\b"),
        ("weight decay = 1e-4", r"(weight_decay|wd)", r"(0?\.0001|1e-4|1e-04)"),
        ("lr = 0.1", r"(lr|learning_rate)", r"\b0?\.1\b"),
        ("batch size = 256", r"(batch_size|batch)", r"\b256\b"),
        ("3x3 conv", r"(kernel_size|Conv2d)", r"\b3\b"),
    ],
    "gcn": [
        ("hidden = 16", r"(hidden|nhid|hid)", r"\b16\b"),
        ("dropout = 0.5", r"dropout", r"\b0?\.5\b"),
        ("weight decay = 5e-4", r"(weight_decay|wd|l2)", r"(5e-4|5e-04|0?\.0005)"),
        ("lr = 0.01", r"(lr|learning_rate)", r"\b0?\.01\b"),
        ("two layers", r"(GraphConv|GCNLayer|gc1|gc2|layer)", r"(gc2|2|two)"),
    ],
}


def hyperparameter_match(paper: str, code: str) -> tuple[int, int, str]:
    hits, detail = 0, []
    for label, name_rx, val_rx in EXPECTED[paper]:
        found = False
        for m in re.finditer(name_rx, code, flags=re.IGNORECASE):
            window = code[max(0, m.start() - 40): m.end() + 40]
            if re.search(val_rx, window, flags=re.IGNORECASE):
                found = True
                break
        hits += int(found)
        detail.append(f"{label}: {'yes' if found else 'no'}")
    return hits, len(EXPECTED[paper]), "; ".join(detail)


def count_annotations(code: str) -> tuple[int, int, int]:
    spec, assumed, deferred = CodeAgent.extract_annotations(code)
    return len(spec), len(assumed), len(deferred)


def log_tests(writer, paper, run, system, suite):
    for t in suite.results:
        writer.writerow([paper, run, system, t.test_id, t.name, int(t.passed),
                         round(t.execution_time_ms, 1), (t.error_message or "")[:300]])


def baseline_prompt(full_text: str) -> str:
    return (
        "Implement the following research paper as a runnable PyTorch project.\n"
        f"Task: {DEFAULT_PAPER_TASK}\n"
        "Output a single Python file in one ```python code block. Define the main model as an "
        "nn.Module subclass.\n\nPAPER:\n" + full_text
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transformer", required=True)
    ap.add_argument("--resnet", required=True)
    ap.add_argument("--gcn", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="pipeline_results.csv")
    ap.add_argument("--tests-out", default="pipeline_tests.csv")
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()

    papers = {"transformer": args.transformer, "resnet": args.resnet, "gcn": args.gcn}
    rag = SessionRAGManager()
    tester = MLTestingAgent()
    root = Path("pipeline_runs")

    res_f = open(args.out, "w", newline="", encoding="utf-8")
    tst_f = open(args.tests_out, "w", newline="", encoding="utf-8")
    res = csv.writer(res_f)
    tst = csv.writer(tst_f)
    res.writerow(["paper", "run", "system", "guardrail_state", "guardrail_attempts", "spec_status_counts",
                  "codegen_success", "files", "spec_tags", "assumed_tags", "deferred_tags",
                  "missing_specs", "fully_grounded", "tests_passed", "tests_total",
                  "hparams_matched", "hparams_total", "hparam_detail", "seconds", "error"])
    tst.writerow(["paper", "run", "system", "test_id", "name", "passed", "ms", "error"])

    for paper, path in papers.items():
        pdf = Path(path)
        report = PDFProcessor().extract_files([str(pdf)])
        full_text = "\n\n".join(f"[Page {p.page}]\n{p.text}" for p in report.pages)

        for run in range(1, args.repeats + 1):
            # ================= SENTRA-AI: Agents 2 -> 3 -> 4 =================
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
                    out_dir = root / paper / f"run{run}" / "sentra"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for f in gen.files:
                        (out_dir / f.filename).write_text(f.code, encoding="utf-8")
                    if gen.files:
                        # Workaround: a generated file may call argparse at import time
                        # (app/ test runner's except Exception misses SystemExit).
                        # We catch SystemExit here so one bad generated file cannot
                        # abort the whole experiment; the failure is recorded, not hidden.
                        try:
                            suite = tester.run_test_suite(gen.files, specs=specs)
                            row["passed"], row["total"] = suite.passed_count, suite.total_tests
                            log_tests(tst, paper, run, "SENTRA-AI", suite)
                        except (Exception, SystemExit) as exc:
                            row["passed"], row["total"] = 0, 10
                            row["err"] = ((row["err"] + "; ") if row["err"] else "") + \
                                f"test_suite_failed: {type(exc).__name__}: {str(exc)[:200]}"
                        all_code = "\n".join(f.code for f in gen.files)
                        row["hp"], row["hpt"], row["hpd"] = hyperparameter_match(paper, all_code)
                else:
                    row["ok"] = "halted_by_guardrail"
            except (Exception, SystemExit) as exc:  # keep going; record the failure
                row["err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                traceback.print_exc()
            finally:
                rag.delete_session(session_id)
            res.writerow([paper, run, "SENTRA-AI", row["state"], row["attempts"], row["counts"], row["ok"],
                          row["nfiles"], row["spec"], row["assumed"], row["deferred"], row["missing"],
                          row["grounded"], row["passed"], row["total"], row["hp"], row["hpt"], row["hpd"],
                          round(time.time() - t0, 1), row["err"]])
            res_f.flush(); tst_f.flush()
            print(f"[{paper} run{run}] SENTRA-AI: state={row['state']} tests={row['passed']}/{row['total']} err={row['err']}")

            # ================= Single-prompt baseline, same tests =================
            if args.skip_baseline:
                continue
            t0 = time.time()
            b = dict(ok="", nfiles=1, spec="", assumed="", deferred="", passed="", total="", hp="", hpt="", hpd="", err="")
            try:
                raw = llm(baseline_prompt(full_text))
                code = CodeAgent.extract_code_block(raw)
                out_dir = root / paper / f"run{run}" / "single_prompt"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "model.py").write_text(code, encoding="utf-8")
                b["spec"], b["assumed"], b["deferred"] = count_annotations(code)
                try:
                    suite = tester.run_test_suite({"model.py": code})
                    b["passed"], b["total"] = suite.passed_count, suite.total_tests
                    log_tests(tst, paper, run, "Single-prompt", suite)
                except (Exception, SystemExit) as exc:
                    b["passed"], b["total"] = 0, 10
                    b["err"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                b["hp"], b["hpt"], b["hpd"] = hyperparameter_match(paper, code)
                b["ok"] = True
            except (Exception, SystemExit) as exc:
                b["err"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                traceback.print_exc()
            res.writerow([paper, run, "Single-prompt", "n/a", "n/a", "n/a", b["ok"], b["nfiles"], b["spec"],
                          b["assumed"], b["deferred"], "n/a", "n/a", b["passed"], b["total"], b["hp"], b["hpt"],
                          b["hpd"], round(time.time() - t0, 1), b["err"]])
            res_f.flush(); tst_f.flush()
            print(f"[{paper} run{run}] Single-prompt: tests={b['passed']}/{b['total']} err={b['err']}")

    res_f.close(); tst_f.close()
    print(f"\nDone. See {args.out} and {args.tests_out}. Hyperparameter matches are an automatic regex check: "
          "verify a sample by hand before quoting 'X of Y matched'.")


if __name__ == "__main__":
    main()
