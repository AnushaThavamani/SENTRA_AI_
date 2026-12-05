from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(dotenv_path=ROOT / ".env")

import llm_provider
import run_pipeline_eval as rpe
from app.agents import ResearchAgent
from app.agents.code_agent import CodeAgent
from app.guardrails.evidence_guardrail import EvidenceGuardrail
from app.orchestration.workflow import DEFAULT_PAPER_TASK
from app.rag import SessionRAGManager
from app.rag.pdf_processor import PDFProcessor
from app.testing.ml_testing_agent import MLTestingAgent


OUT = ROOT / "results_final" / "02_codegen"
PROJECT_ROOT = OUT / "projects"
RESULTS_PATH = OUT / "pipeline_results_resume_gemini.csv"
TESTS_PATH = OUT / "pipeline_tests_resume_gemini.csv"
LOG_PATH = ROOT / "results_final" / "logs" / "llm_calls.jsonl"
MANIFEST_PATH = ROOT / "results_final" / "MANIFEST.csv"
PARTIAL_RESULTS = ROOT / "results" / "pipeline_results_orig.csv"

PAPERS = {
    "transformer": ROOT / "Attention.pdf",
    "resnet": ROOT / "ML.pdf",
    "gcn": ROOT / "semisupervised.pdf",
}
SYSTEM_DIRS = {
    "SENTRA-AI": "sentra",
    "Single-prompt": "single_prompt",
    "RAG-only": "rag_only",
}
SYSTEM_KEYS = {
    "SENTRA-AI": "sentra",
    "Single-prompt": "single",
    "RAG-only": "ragonly",
}
RESULT_FIELDS = [
    "paper", "run", "system", "guardrail_state", "guardrail_attempts",
    "spec_status_counts", "codegen_success", "files", "spec_tags",
    "assumed_tags", "deferred_tags", "missing_specs", "fully_grounded",
    "tests_passed", "tests_total", "hparams_matched", "hparams_total",
    "hparam_detail", "seconds", "error",
]
TEST_FIELDS = ["paper", "run", "system", "test_id", "name", "passed", "ms", "error"]
LOGICAL_EVENT_FIELDS = {
    "model": "",
    "temperature": "",
    "prompt_sha256": "",
    "timestamp_utc": "",
}

_CURRENT_PROMPT = ""
_CURRENT_REQUEST = 0
_HTTP_ATTEMPT = 0
_ORIGINAL_URLOPEN = llm_provider.urllib.request.urlopen
_TEMPERATURE = llm_provider._generation_params()[0]


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=True) + "\n")
        stream.flush()


def sync_manifest() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest is missing: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    known_paths = {row["path"] for row in rows}
    additions = []
    for path in sorted((ROOT / "results_final").rglob("*")):
        if not path.is_file() or path == MANIFEST_PATH:
            continue
        relative = path.relative_to(ROOT / "results_final").as_posix()
        if relative in known_paths:
            continue
        if relative == "scripts/resume_codegen_gemini.py":
            task, description = "phase_b_resume", "Gemini continuation runner with per-call metadata logging"
        elif relative == "logs/llm_calls.jsonl":
            task, description = "phase_b_resume", "LLM request and HTTP attempt metadata"
        elif relative.startswith("02_codegen/projects/"):
            task, description = "phase_b_resume", "Generated project file"
        else:
            task, description = "phase_b_resume", "Resumed pipeline output"
        additions.append({
            "task": task,
            "path": relative,
            "description": description,
            "produced_by_script": "scripts/resume_codegen_gemini.py",
            "created_at": datetime.fromtimestamp(path.stat().st_ctime, timezone.utc).isoformat(),
        })
    if additions:
        with MANIFEST_PATH.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["task", "path", "description", "produced_by_script", "created_at"],
            )
            writer.writerows(additions)


def call_event(kind: str, *, error: str = "") -> dict:
    return {
        "event": kind,
        "request_id": _CURRENT_REQUEST,
        "model": llm_provider.current_model_name(),
        "temperature": _TEMPERATURE,
        "prompt_sha256": hashlib.sha256(_CURRENT_PROMPT.encode("utf-8")).hexdigest(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "error": error,
    }


def logged_urlopen(request, *args, **kwargs):
    global _HTTP_ATTEMPT
    _HTTP_ATTEMPT += 1
    append_jsonl(
        LOG_PATH,
        {
            **call_event("http_attempt"),
            "http_attempt": _HTTP_ATTEMPT,
        },
    )
    return _ORIGINAL_URLOPEN(request, *args, **kwargs)


def llm(prompt: str) -> str:
    global _CURRENT_PROMPT, _CURRENT_REQUEST, _HTTP_ATTEMPT
    _CURRENT_PROMPT = prompt
    _CURRENT_REQUEST += 1
    _HTTP_ATTEMPT = 0
    append_jsonl(LOG_PATH, call_event("request_started"))
    try:
        answer = llm_provider.call_llm(prompt)
    except Exception as exc:
        append_jsonl(LOG_PATH, call_event("request_failed", error=f"{type(exc).__name__}: {exc}"))
        raise
    if not answer:
        append_jsonl(LOG_PATH, call_event("request_failed", error="Provider returned no response"))
        raise RuntimeError("LLM call failed")
    append_jsonl(LOG_PATH, call_event("request_completed"))
    return answer


def create_or_open_csv(path: Path, fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        if header != fields:
            raise ValueError(f"Existing output has an unexpected header: {path}")
        return path.open("a", encoding="utf-8", newline="")
    stream = path.open("x", encoding="utf-8", newline="")
    writer = csv.writer(stream)
    writer.writerow(fields)
    stream.flush()
    return stream


def existing_partial_slots() -> set[tuple[str, int, str]]:
    slots = set()
    with PARTIAL_RESULTS.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            slots.add((row["paper"], int(row["run"]), row["system"]))
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                slots.add((row["paper"], int(row["run"]), row["system"]))
    return slots


def record_tests(writer, stream, paper, run, system, suite):
    for result in suite.results:
        writer.writerow([
            paper,
            run,
            system,
            result.test_id,
            result.name,
            int(result.passed),
            round(result.execution_time_ms, 1),
            result.error_message or "",
        ])
    stream.flush()


def test_generated_code(tester, writer, stream, paper, run, system, generated, specs=None):
    try:
        suite = tester.run_test_suite(generated, specs=specs)
        record_tests(writer, stream, paper, run, system, suite)
        return suite.passed_count, suite.total_tests
    except Exception as exc:
        return 0, 10


def write_result(writer, stream, row):
    writer.writerow(row)
    stream.flush()


def run_sentra(paper, run, pdf, rag, tester, result_writer, result_stream, test_writer, test_stream):
    start = time.time()
    out_dir = PROJECT_ROOT / paper / f"run{run}" / SYSTEM_DIRS["SENTRA-AI"]
    row = {
        "paper": paper,
        "run": run,
        "system": "SENTRA-AI",
        "guardrail_state": "",
        "guardrail_attempts": "",
        "spec_status_counts": "",
        "codegen_success": "",
        "files": "",
        "spec_tags": "",
        "assumed_tags": "",
        "deferred_tags": "",
        "missing_specs": "",
        "fully_grounded": "",
        "tests_passed": "",
        "tests_total": "",
        "hparams_matched": "",
        "hparams_total": "",
        "hparam_detail": "",
        "error": "",
    }
    if out_dir.exists():
        row["error"] = "Target project directory already exists; refusing to overwrite."
        row["codegen_success"] = "not_started_existing_target"
        row["seconds"] = round(time.time() - start, 1)
        write_result(result_writer, result_stream, row)
        return

    session_id = rag.create_session()
    try:
        rag.add_documents(session_id, [(pdf.name, pdf.read_bytes())])
        guardrail = EvidenceGuardrail(max_attempts=3).validate(
            session_id, DEFAULT_PAPER_TASK, ResearchAgent(rag, llm_callable=llm)
        )
        row["guardrail_state"] = str(getattr(guardrail, "terminal_state", ""))
        row["guardrail_attempts"] = getattr(guardrail, "attempt_count", "")
        specs = getattr(guardrail, "grounded_specs", {}) or {}
        row["spec_status_counts"] = dict(
            Counter(str((value or {}).get("status", "?")) for value in specs.values())
        )
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "specs.json").write_text(
            json.dumps(specs, indent=2, default=str), encoding="utf-8"
        )
        run_info = {
            "terminal_state": row["guardrail_state"],
            "attempt_count": row["guardrail_attempts"],
            "halt_reason": getattr(guardrail, "reason", None),
        }
        (out_dir / "run_info.json").write_text(
            json.dumps(run_info, indent=2, default=str), encoding="utf-8"
        )
        if not getattr(guardrail, "code_generation_allowed", False):
            row["codegen_success"] = "halted_by_guardrail"
        else:
            generated = CodeAgent(llm_fn=llm).generate_implementation(guardrail)
            row["codegen_success"] = generated.success
            row["files"] = len(generated.files)
            row["spec_tags"] = sum(len(file.spec_citations_found) for file in generated.files)
            row["assumed_tags"] = sum(len(file.assumptions_found) for file in generated.files)
            row["deferred_tags"] = sum(len(file.deferred) for file in generated.files)
            row["missing_specs"] = ", ".join(generated.missing_specs)
            row["fully_grounded"] = generated.fully_grounded
            for file in generated.files:
                target = out_dir / file.filename
                if target.exists():
                    raise FileExistsError(f"Generated file target already exists: {target}")
                target.write_text(file.code, encoding="utf-8")
            if generated.files:
                row["tests_passed"], row["tests_total"] = test_generated_code(
                    tester, test_writer, test_stream, paper, run, "SENTRA-AI",
                    generated.files, specs=specs,
                )
                code = "\n".join(file.code for file in generated.files)
                row["hparams_matched"], row["hparams_total"], row["hparam_detail"] = (
                    rpe.hyperparameter_match(paper, code)
                )
            if not generated.success:
                row["error"] = f"codegen_failed: {generated.error_reason or 'unknown reason'}"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        traceback.print_exc()
    finally:
        rag.delete_session(session_id)
    row["seconds"] = round(time.time() - start, 1)
    write_result(result_writer, result_stream, row)
    print(
        f"[{paper} run{run}] SENTRA-AI: state={row['guardrail_state']} "
        f"tests={row['tests_passed']}/{row['tests_total']} error={row['error']}"
    )


def run_single(paper, run, pdf, full_text, tester, result_writer, result_stream, test_writer, test_stream):
    start = time.time()
    out_dir = PROJECT_ROOT / paper / f"run{run}" / SYSTEM_DIRS["Single-prompt"]
    row = {
        "paper": paper, "run": run, "system": "Single-prompt",
        "guardrail_state": "n/a", "guardrail_attempts": "n/a",
        "spec_status_counts": "n/a", "files": 1,
        "error": "", "tests_passed": "", "tests_total": "",
    }
    if out_dir.exists():
        row["codegen_success"] = "not_started_existing_target"
        row["error"] = "Target project directory already exists; refusing to overwrite."
        row["seconds"] = round(time.time() - start, 1)
        write_result(result_writer, result_stream, row)
        return
    try:
        code = CodeAgent.extract_code_block(llm(rpe.baseline_prompt(full_text)))
        out_dir.mkdir(parents=True, exist_ok=False)
        target = out_dir / "model.py"
        if target.exists():
            raise FileExistsError(f"Generated file target already exists: {target}")
        target.write_text(code, encoding="utf-8")
        row["spec_tags"], row["assumed_tags"], row["deferred_tags"] = rpe.count_annotations(code)
        row["tests_passed"], row["tests_total"] = test_generated_code(
            tester, test_writer, test_stream, paper, run, "Single-prompt", {"model.py": code}
        )
        row["hparams_matched"], row["hparams_total"], row["hparam_detail"] = (
            rpe.hyperparameter_match(paper, code)
        )
        row["codegen_success"] = True
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        row["codegen_success"] = False
        traceback.print_exc()
    row["seconds"] = round(time.time() - start, 1)
    write_result(result_writer, result_stream, row)
    print(
        f"[{paper} run{run}] Single-prompt: tests={row['tests_passed']}/"
        f"{row['tests_total']} error={row['error']}"
    )


def run_rag_only(paper, run, pdf, rag, tester, result_writer, result_stream, test_writer, test_stream):
    start = time.time()
    out_dir = PROJECT_ROOT / paper / f"run{run}" / SYSTEM_DIRS["RAG-only"]
    row = {
        "paper": paper, "run": run, "system": "RAG-only",
        "guardrail_state": "n/a", "guardrail_attempts": "n/a",
        "spec_status_counts": "n/a", "error": "",
    }
    if out_dir.exists():
        row["codegen_success"] = "not_started_existing_target"
        row["error"] = "Target project directory already exists; refusing to overwrite."
        row["seconds"] = round(time.time() - start, 1)
        write_result(result_writer, result_stream, row)
        return
    session_id = rag.create_session()
    try:
        rag.add_documents(session_id, [(pdf.name, pdf.read_bytes())])
        evidence = rag.retrieve(session_id, DEFAULT_PAPER_TASK, top_k=8)
        context = "\n\n".join(
            f"[{index + 1}] {item.get('text', '')}" for index, item in enumerate(evidence)
        )
        prompt = (
            "You are an expert ML engineer. Write a single runnable PyTorch file "
            "implementing this paper.\n"
            f"Context:\n{context}\n\nTask: {DEFAULT_PAPER_TASK}\n"
            "Output ONLY a ```python code block."
        )
        code = CodeAgent.extract_code_block(llm(prompt))
        out_dir.mkdir(parents=True, exist_ok=False)
        target = out_dir / "model.py"
        if target.exists():
            raise FileExistsError(f"Generated file target already exists: {target}")
        target.write_text(code, encoding="utf-8")
        row["files"] = 1
        row["codegen_success"] = True
        row["spec_tags"], row["assumed_tags"], row["deferred_tags"] = rpe.count_annotations(code)
        row["tests_passed"], row["tests_total"] = test_generated_code(
            tester, test_writer, test_stream, paper, run, "RAG-only", {"model.py": code}
        )
        row["hparams_matched"], row["hparams_total"], row["hparam_detail"] = (
            rpe.hyperparameter_match(paper, code)
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        row["codegen_success"] = False
        traceback.print_exc()
    finally:
        rag.delete_session(session_id)
    row["seconds"] = round(time.time() - start, 1)
    write_result(result_writer, result_stream, row)
    print(
        f"[{paper} run{run}] RAG-only: tests={row['tests_passed']}/"
        f"{row['tests_total']} error={row['error']}"
    )


def main():
    if llm_provider.backend_name() != "gemini":
        raise RuntimeError(
            f"Expected Gemini from the local environment, got {llm_provider.backend_name()}."
        )
    if not (ROOT / ".env").is_file():
        raise FileNotFoundError("The repository .env file is not present.")
    if not PARTIAL_RESULTS.is_file():
        raise FileNotFoundError(f"Interrupted Phase B result file is missing: {PARTIAL_RESULTS}")
    if not LOG_PATH.exists():
        with LOG_PATH.open("x", encoding="utf-8"):
            pass

    llm_provider.urllib.request.urlopen = logged_urlopen
    result_stream = create_or_open_csv(RESULTS_PATH, RESULT_FIELDS)
    test_stream = create_or_open_csv(TESTS_PATH, TEST_FIELDS)
    sync_manifest()
    result_writer = csv.DictWriter(result_stream, fieldnames=RESULT_FIELDS, extrasaction="ignore")
    test_writer = csv.writer(test_stream)
    completed = existing_partial_slots()
    rag = SessionRAGManager()
    tester = MLTestingAgent()
    pdf_reports = {}

    try:
        for paper, pdf in PAPERS.items():
            if not pdf.is_file():
                raise FileNotFoundError(f"Paper PDF not found: {pdf}")
            report = PDFProcessor().extract_files([str(pdf)])
            full_text = "\n\n".join(f"[Page {page.page}]\n{page.text}" for page in report.pages)
            pdf_reports[paper] = (pdf, full_text)

        for paper in ("transformer", "resnet", "gcn"):
            pdf, full_text = pdf_reports[paper]
            for run in range(1, 4):
                for system in ("SENTRA-AI", "Single-prompt", "RAG-only"):
                    slot = (paper, run, system)
                    if slot in completed:
                        continue
                    target = (
                        PROJECT_ROOT / paper / f"run{run}" / SYSTEM_DIRS[system]
                    )
                    if target.exists():
                        row = {
                            "paper": paper,
                            "run": run,
                            "system": system,
                            "guardrail_state": "",
                            "guardrail_attempts": "",
                            "spec_status_counts": "",
                            "codegen_success": "not_started_existing_target",
                            "files": "",
                            "spec_tags": "",
                            "assumed_tags": "",
                            "deferred_tags": "",
                            "missing_specs": "",
                            "fully_grounded": "",
                            "tests_passed": "",
                            "tests_total": "",
                            "hparams_matched": "",
                            "hparams_total": "",
                            "hparam_detail": "",
                            "seconds": 0,
                            "error": "Target project directory existed without a result row; no overwrite attempted.",
                        }
                        write_result(result_writer, result_stream, row)
                        completed.add(slot)
                        continue
                    if system == "SENTRA-AI":
                        run_sentra(
                            paper, run, pdf, rag, tester, result_writer, result_stream,
                            test_writer, test_stream,
                        )
                    elif system == "Single-prompt":
                        run_single(
                            paper, run, pdf, full_text, tester, result_writer, result_stream,
                            test_writer, test_stream,
                        )
                    else:
                        run_rag_only(
                            paper, run, pdf, rag, tester, result_writer, result_stream,
                            test_writer, test_stream,
                        )
                    completed.add(slot)
                    sync_manifest()
    finally:
        result_stream.close()
        test_stream.close()
        llm_provider.urllib.request.urlopen = _ORIGINAL_URLOPEN
        sync_manifest()

    print(f"Gemini model: {llm_provider.current_model_name()}")
    print(f"Temperature: {_TEMPERATURE}")
    print(f"Result rows: {RESULTS_PATH}")
    print(f"Test rows: {TESTS_PATH}")
    print(f"Call log: {LOG_PATH}")


if __name__ == "__main__":
    main()
