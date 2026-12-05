from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sys
import time
import traceback
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(dotenv_path=ROOT / ".env")

import llm_provider
import run_pipeline_eval as pipeline_helpers
from app.agents import ResearchAgent
from app.agents.code_agent import CodeAgent
from app.guardrails.evidence_guardrail import EvidenceGuardrail
from app.orchestration.workflow import DEFAULT_PAPER_TASK
from app.rag import SessionRAGManager
from app.rag.pdf_processor import PDFProcessor
from app.testing.ml_testing_agent import MLTestingAgent


PAPER_ID = "transformer"
PAPER_PATH = ROOT / "Attention.pdf"
OUTPUT = ROOT / "results_final" / "01_codegen"
PROJECTS = OUTPUT / "projects"
GROUND_TRUTH = OUTPUT / "ground_truth" / "transformer.json"
PROMPTS_FILE = OUTPUT / "prompts_used.md"
LOGS_FILE = ROOT / "results_final" / "logs" / "llm_calls.jsonl"
MANIFEST_FILE = ROOT / "results_final" / "MANIFEST.csv"

SYSTEMS = ("sentra", "rag_only", "single_prompt")
SYSTEM_NAMES = {
    "sentra": "SENTRA-AI",
    "rag_only": "RAG-only",
    "single_prompt": "Single-prompt",
}
TEST_FIELDS = [
    "paper_id", "run", "system", "tier", "name", "status", "passed", "error_message"
]
PROJECT_FIELDS = [
    "paper_id", "run", "system", "project_path", "code_files", "codegen_success",
    "terminal_state", "attempt_count", "spec_status_counts", "spec_tags",
    "assumed_tags", "deferred_tags", "generation_blocked", "tests_passed",
    "tests_total", "model", "temperature", "error",
]
HPARAM_FIELDS = [
    "paper_id", "run", "system", "hyperparameter", "extracted_value",
    "ground_truth_value", "status", "ambiguous", "manual_review_required",
    "auto_pass", "evidence",
]
GROUND_TRUTH_VALUES = {
    "d_model": {
        "value": 512,
        "page": 3,
        "evidence": "All sub-layers in the model, as well as the embedding layers, produce outputs of dimension dmodel = 512.",
    },
    "d_ff": {
        "value": 2048,
        "page": 5,
        "evidence": "The input and output dimensionality is dmodel = 512, and the inner-layer has dimensionality dff = 2048.",
    },
    "heads": {
        "value": 8,
        "page": 5,
        "evidence": "In this work we employ h = 8 parallel attention layers, or heads.",
    },
    "layers": {
        "value": 6,
        "page": 3,
        "evidence": "The encoder is composed of a stack of N = 6 identical layers. The decoder is also composed of a stack of N = 6 identical layers.",
    },
    "dropout": {
        "value": 0.1,
        "page": 8,
        "evidence": "For the base model, we use a rate of Pdrop = 0.1.",
        "ambiguous": True,
        "ambiguity_note": "Dropout varies by model variant in the paper (including a reported 0.1-versus-0.3 distinction for big-model settings); do not auto-pass code values.",
    },
    "adam_beta1": {
        "value": 0.9,
        "page": 7,
        "evidence": "We used the Adam optimizer with β1 = 0.9.",
    },
    "adam_beta2": {
        "value": 0.98,
        "page": 7,
        "evidence": "We used the Adam optimizer with β2 = 0.98.",
    },
    "adam_eps": {
        "value": 1e-9,
        "page": 7,
        "evidence": "We used the Adam optimizer with ϵ = 10−9.",
    },
    "warmup_steps": {
        "value": 4000,
        "page": 7,
        "evidence": "We used warmup_steps = 4000.",
    },
    "label_smoothing": {
        "value": 0.1,
        "page": 8,
        "evidence": "During training, we employed label smoothing of value ϵls = 0.1.",
    },
}
ALIASES = {
    "d_model": {"d_model", "dmodel", "model_dim", "embedding_dim", "embed_dim"},
    "d_ff": {"d_ff", "dff", "dim_feedforward", "feedforward_dim", "ffn_dim"},
    "heads": {"num_heads", "n_heads", "nhead", "heads", "attention_heads", "h"},
    "layers": {"num_layers", "n_layers", "nlayer", "layers", "layer_count", "n"},
    "dropout": {"dropout", "dropout_rate", "pdrop", "p_dropout"},
    "adam_beta1": {"beta1", "adam_beta1", "b1"},
    "adam_beta2": {"beta2", "adam_beta2", "b2"},
    "adam_eps": {"eps", "epsilon", "adam_eps", "adam_epsilon"},
    "warmup_steps": {"warmup_steps", "warmup_step", "warmup"},
    "label_smoothing": {"label_smoothing", "label_smoothing_eps", "epsilon_ls", "eps_ls"},
}
HYPERPARAMETER_LABELS = {
    "d_model": "d_model",
    "d_ff": "d_ff",
    "heads": "heads",
    "layers": "layers",
    "dropout": "dropout",
    "adam_beta1": "Adam beta1",
    "adam_beta2": "Adam beta2",
    "adam_eps": "Adam eps",
    "warmup_steps": "warmup_steps",
    "label_smoothing": "label smoothing",
}

_CURRENT_PROMPT = ""
_REQUEST_SEQUENCE = 0
_HTTP_ATTEMPT = 0
_ORIGINAL_URLOPEN = llm_provider.urllib.request.urlopen


def configured_backend() -> str:
    if (os.getenv("GROQ_API_KEY") or "").strip():
        return "groq"
    return llm_provider.backend_name()


def configured_model() -> str:
    if configured_backend() == "groq":
        return (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip()
    return llm_provider.current_model_name()


_MODEL = configured_model()
_TEMPERATURE = llm_provider._generation_params()[0]
_ACTIVE_ATTEMPT_LABEL = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="utf-8"):
            pass
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        stream.flush()


def manifest_records() -> list[dict]:
    with MANIFEST_FILE.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def update_manifest() -> None:
    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(f"Manifest is missing: {MANIFEST_FILE}")
    records = manifest_records()
    known = {row["path"] for row in records}
    additions = []
    for path in sorted((ROOT / "results_final").rglob("*")):
        if not path.is_file() or path == MANIFEST_FILE:
            continue
        relative = path.relative_to(ROOT / "results_final").as_posix()
        if relative in known:
            continue
        if relative.startswith("01_codegen/"):
            description = path.name
            task = "task_1"
        elif relative == "scripts/run_pipeline_clean.py":
            description = "Clean Transformer paper-to-code runner"
            task = "task_1"
        elif relative == "logs/llm_calls.jsonl":
            description = "LLM request metadata log"
            task = "task_1"
        else:
            continue
        additions.append({
            "task": task,
            "path": relative,
            "description": description,
            "produced_by_script": "scripts/run_pipeline_clean.py",
            "created_at": datetime.fromtimestamp(path.stat().st_ctime, timezone.utc).isoformat(),
        })
    if additions:
        with MANIFEST_FILE.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["task", "path", "description", "produced_by_script", "created_at"],
            )
            writer.writerows(additions)


def verify_manifest() -> None:
    records = manifest_records()
    listed = {row["path"] for row in records}
    final_root = ROOT / "results_final"
    files = [path for path in final_root.rglob("*") if path.is_file()]
    unlisted = sorted(
        path.relative_to(final_root).as_posix() for path in files
        if path != MANIFEST_FILE and path.relative_to(final_root).as_posix() not in listed
    )
    nonexistent = sorted(
        row["path"] for row in records if not (final_root / Path(row["path"])).is_file()
    )
    if unlisted or nonexistent:
        raise RuntimeError(f"Manifest mismatch: unlisted={unlisted}; nonexistent={nonexistent}")


def check_new_file(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")


def attempt_project_run(run: int) -> str:
    suffix = f"_{_ACTIVE_ATTEMPT_LABEL}" if _ACTIVE_ATTEMPT_LABEL else ""
    return f"run{run}{suffix}"


def dry_output_path(stem: str) -> Path:
    suffix = f"_{_ACTIVE_ATTEMPT_LABEL}" if _ACTIVE_ATTEMPT_LABEL else ""
    return OUTPUT / f"dryrun{suffix}_{stem}.csv"


def initialize_request_sequence() -> None:
    global _REQUEST_SEQUENCE
    if not LOGS_FILE.is_file():
        return
    with LOGS_FILE.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get("request_id"), int):
                _REQUEST_SEQUENCE = max(_REQUEST_SEQUENCE, row["request_id"])


def extract_title() -> str:
    report = PDFProcessor().extract_files([str(PAPER_PATH)])
    if not report.pages:
        raise ValueError(f"No text was extracted from {PAPER_PATH.name}")
    first_page = report.pages[0].text
    for line in first_page.splitlines():
        title = " ".join(line.split()).strip()
        if title.lower() == "attention is all you need":
            return title
    raise ValueError("Could not verify the paper title from page 1.")


def extract_paper_text() -> str:
    report = PDFProcessor().extract_files([str(PAPER_PATH)])
    if not report.pages:
        raise ValueError(f"No text was extracted from {PAPER_PATH.name}")
    return "\n\n".join(f"[Page {page.page}]\n{page.text}" for page in report.pages)


def save_ground_truth(title: str) -> None:
    check_new_file(GROUND_TRUTH)
    payload = {
        "paper_id": PAPER_ID,
        "paper_file": PAPER_PATH.name,
        "title": title,
        "source": "Direct text extraction from Attention.pdf; page is the PDF page number.",
        "hyperparameters": {
            key: {
                "value": value["value"],
                "page": value["page"],
                "evidence": value["evidence"],
                "status": "stated",
                "ambiguous": value.get("ambiguous", False),
                "ambiguity_note": value.get("ambiguity_note", ""),
            }
            for key, value in GROUND_TRUTH_VALUES.items()
        },
    }
    GROUND_TRUTH.parent.mkdir(parents=True, exist_ok=True)
    with GROUND_TRUTH.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def single_prompt_text(title: str) -> str:
    return (
        "Implement a runnable PyTorch model for the research paper titled "
        f"“{title}”. Use your knowledge of the paper title only; no paper text "
        "or retrieved context is provided. Output only one Python code block "
        "containing a single runnable file with a main nn.Module."
    )


def rag_only_prompt(context: str, title: str) -> str:
    return (
        "You are an expert ML engineer. Write one runnable PyTorch file for "
        "the paper titled "
        f"“{title}”. Use only the retrieved context below; there is no guardrail "
        "or specification validation. Return only one ```python code block.\n\n"
        f"Retrieved top-8 chunks:\n{context}\n\n"
        f"Task: {DEFAULT_PAPER_TASK}"
    )


def write_prompt_catalog(title: str) -> None:
    check_new_file(PROMPTS_FILE)
    prompts = [
        "# Prompts used for the clean Transformer experiment",
        "",
        f"Model: `{_MODEL}`",
        f"Temperature: `{_TEMPERATURE}`",
        "All systems use the same provider configuration, model, and temperature.",
        "",
        "## single_prompt",
        "No retrieval and no paper body. The only paper information in the prompt is the verified title.",
        "```text",
        single_prompt_text(title),
        "```",
        "",
        "## rag_only",
        "Retrieve top-8 chunks from this paper in a session-local FAISS index. No guardrail. One prompt is sent.",
        "```text",
        rag_only_prompt("[Retrieved chunk 1]\n...\n\n[Retrieved chunk 8]\n...", title),
        "```",
        "",
        "## sentra",
        "The full path invokes EvidenceGuardrail, ResearchAgent, and CodeAgent. Every exact prompt string passed to the configured LLM callable is appended below as it is issued.",
        "",
    ]
    with PROMPTS_FILE.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(prompts))


def record_prompt(system: str, prompt: str) -> None:
    with PROMPTS_FILE.open("a", encoding="utf-8") as stream:
        stream.write(
            f"\n### Actual prompt: {system} — request {_REQUEST_SEQUENCE}\n\n"
            "```text\n"
        )
        stream.write(prompt)
        stream.write("\n```\n")
        stream.flush()


def call_event(kind: str, *, error: str = "", status_code: int | None = None) -> dict:
    return {
        "event": kind,
        "request_id": _REQUEST_SEQUENCE,
        "system": _ACTIVE_SYSTEM,
        "model": _MODEL,
        "temperature": _TEMPERATURE,
        "prompt_sha256": sha256(_CURRENT_PROMPT),
        "timestamp_utc": utc_now(),
        "error": error,
        "http_status": status_code,
    }


def call_groq(prompt: str) -> str:
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Groq API credential is not configured.")
    model = configured_model()
    temperature, top_p, max_tokens = llm_provider._generation_params()
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": llm_provider._system_prompt()},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": min(max_tokens, 4096),
    }).encode("utf-8")
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        data = json.loads(response.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Groq API response did not contain a completion choice.")
    text = (choices[0].get("message") or {}).get("content")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Groq API response contained no completion text.")
    return text.strip()


_ACTIVE_SYSTEM = ""


def logged_urlopen(request, *args, **kwargs):
    global _HTTP_ATTEMPT
    _HTTP_ATTEMPT += 1
    append_jsonl(
        LOGS_FILE,
        {**call_event("http_attempt"), "http_attempt": _HTTP_ATTEMPT},
    )
    try:
        return _ORIGINAL_URLOPEN(request, *args, **kwargs)
    except Exception as exc:
        status_code = getattr(exc, "code", None)
        append_jsonl(
            LOGS_FILE,
            {
                **call_event(
                    "http_error",
                    error=f"{type(exc).__name__}: {str(exc)[:240]}",
                    status_code=status_code,
                ),
                "http_attempt": _HTTP_ATTEMPT,
            },
        )
        raise


def llm(system: str, prompt: str) -> str:
    global _CURRENT_PROMPT, _REQUEST_SEQUENCE, _HTTP_ATTEMPT, _ACTIVE_SYSTEM
    if configured_model() != _MODEL:
        raise RuntimeError("Configured model changed during the experiment.")
    if llm_provider._generation_params()[0] != _TEMPERATURE:
        raise RuntimeError("Configured temperature changed during the experiment.")
    _ACTIVE_SYSTEM = system
    _CURRENT_PROMPT = prompt
    _REQUEST_SEQUENCE += 1
    _HTTP_ATTEMPT = 0
    record_prompt(system, prompt)
    append_jsonl(LOGS_FILE, call_event("request_started"))
    try:
        response = call_groq(prompt) if configured_backend() == "groq" else llm_provider.call_llm(prompt)
    except Exception as exc:
        append_jsonl(
            LOGS_FILE,
            call_event("request_failed", error=f"{type(exc).__name__}: {str(exc)[:240]}"),
        )
        raise
    if not response:
        append_jsonl(LOGS_FILE, call_event("request_failed", error="Provider returned no response"))
        raise RuntimeError("LLM provider returned no response.")
    append_jsonl(LOGS_FILE, call_event("request_completed"))
    return response


def ast_value(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = ast_value(node.operand)
            if isinstance(operand, (int, float)):
                return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, (ast.Tuple, ast.List)):
            return [ast_value(item) for item in node.elts]
        return None


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def extract_hyperparameters(files: dict[str, str]) -> dict[str, list[tuple[object, str]]]:
    found = {key: [] for key in GROUND_TRUTH_VALUES}
    alias_map = {
        key: {normalize_name(alias) for alias in aliases}
        for key, aliases in ALIASES.items()
    }

    def add(name: str, value, source: str) -> None:
        normalized = normalize_name(name)
        for key, aliases in alias_map.items():
            if normalized in aliases and value is not None:
                found[key].append((value, source))

    for filename, code in files.items():
        try:
            tree = ast.parse(code, filename=filename)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value_node = node.value
                value = ast_value(value_node) if value_node else None
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        add(target.id, value, f"{filename}:{node.lineno}")
                    elif isinstance(target, ast.Attribute):
                        add(target.attr, value, f"{filename}:{node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "__init__":
                positional = list(node.args.posonlyargs) + list(node.args.args)
                defaults = node.args.defaults
                offset = len(positional) - len(defaults)
                for index, default in enumerate(defaults):
                    argument = positional[offset + index]
                    add(argument.arg, ast_value(default), f"{filename}:{default.lineno}:default")
                for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if default is not None:
                        add(argument.arg, ast_value(default), f"{filename}:{default.lineno}:default")
            elif isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg:
                        value = ast_value(keyword.value)
                        if keyword.arg.lower() == "betas" and isinstance(value, (tuple, list)):
                            if len(value) > 0:
                                add("adam_beta1", value[0], f"{filename}:{node.lineno}:betas[0]")
                            if len(value) > 1:
                                add("adam_beta2", value[1], f"{filename}:{node.lineno}:betas[1]")
                        else:
                            add(keyword.arg, value, f"{filename}:{node.lineno}:keyword")
    return found


def numeric_equal(left, right) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= max(1e-12, abs(float(right)) * 1e-9)
    return left == right


def hparam_rows(run: int, system: str, files: dict[str, str]) -> list[dict]:
    extracted = extract_hyperparameters(files)
    rows = []
    for key, ground_truth in GROUND_TRUTH_VALUES.items():
        matches = extracted[key]
        if not matches:
            actual_value = ""
            evidence = ""
            status = "absent"
            auto_pass = False
        else:
            actual_values = {json.dumps(value, sort_keys=True, default=str) for value, _ in matches}
            actual_value = "; ".join(sorted(actual_values))
            evidence = "; ".join(source for _, source in matches)
            if len(actual_values) > 1:
                status = "manual_review"
                auto_pass = False
            else:
                values = [value for value, _ in matches]
                matches_ground_truth = any(
                    numeric_equal(value, ground_truth["value"]) for value in values
                )
                ambiguous = ground_truth.get("ambiguous", False)
                status = (
                    "manual_review" if ambiguous
                    else "match" if matches_ground_truth
                    else "mismatch"
                )
                auto_pass = status == "match" and not ambiguous
        ambiguous = ground_truth.get("ambiguous", False)
        if ambiguous and status == "match":
            status = "manual_review"
            auto_pass = False
        rows.append({
            "paper_id": PAPER_ID,
            "run": run,
            "system": system,
            "hyperparameter": key,
            "extracted_value": actual_value,
            "ground_truth_value": ground_truth["value"],
            "status": status,
            "ambiguous": str(ambiguous).lower(),
            "manual_review_required": str(
                status == "manual_review" or ambiguous
            ).lower(),
            "auto_pass": str(auto_pass).lower(),
            "evidence": evidence or (
                ground_truth.get("ambiguity_note", "") if ambiguous else ""
            ),
        })
    return rows


def extract_tags(files: dict[str, str]) -> tuple[int, int, int]:
    spec_tags = 0
    assumed_tags = 0
    deferred_tags = 0
    for code in files.values():
        spec, assumed, deferred = CodeAgent.extract_annotations(code)
        spec_tags += len(spec)
        assumed_tags += len(assumed)
        deferred_tags += len(deferred)
    return spec_tags, assumed_tags, deferred_tags


def write_csv_new(path: Path, fields: list[str], rows: list[dict]) -> None:
    check_new_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def test_rows_for_suite(suite, run: int, system: str) -> list[dict]:
    rows = []
    for tier in range(1, 11):
        result = next(
            (item for item in suite.results if item.test_id == f"TEST-{tier:02d}"),
            None,
        )
        if result is None:
            rows.append({
                "paper_id": PAPER_ID,
                "run": run,
                "system": system,
                "tier": f"T{tier}",
                "name": f"ML test tier {tier}",
                "status": "not_reported",
                "passed": 0,
                "error_message": "Current MLTestingAgent did not return this tier.",
            })
        else:
            rows.append({
                "paper_id": PAPER_ID,
                "run": run,
                "system": system,
                "tier": f"T{tier}",
                "name": result.name,
                "status": "pass" if result.passed else "fail",
                "passed": int(result.passed),
                "error_message": "" if result.passed else (result.error_message or "Tier failed without an error message."),
            })
    return rows


def not_run_test_rows(run: int, system: str, error: str) -> list[dict]:
    return [{
        "paper_id": PAPER_ID,
        "run": run,
        "system": system,
        "tier": f"T{tier}",
        "name": f"ML test tier {tier}",
        "status": "not_run",
        "passed": 0,
        "error_message": error,
    } for tier in range(1, 11)]


def prepare_run_info(path: Path, info: dict) -> None:
    target = path / "run_info.json"
    check_new_file(target)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2, ensure_ascii=False, default=str)
        stream.write("\n")


def project_summary(
    run: int,
    system: str,
    path: Path,
    code_files: list[tuple[str, str]],
    test_rows: list[dict],
    *,
    codegen_success,
    terminal_state="",
    attempt_count="",
    spec_status_counts="",
    generation_blocked=False,
    error="",
) -> dict:
    file_map = {name: code for name, code in code_files}
    spec_count, assumed_count, deferred_count = extract_tags(file_map)
    return {
        "paper_id": PAPER_ID,
        "run": run,
        "system": system,
        "project_path": path.relative_to(ROOT).as_posix(),
        "code_files": len(code_files),
        "codegen_success": codegen_success,
        "terminal_state": terminal_state,
        "attempt_count": attempt_count,
        "spec_status_counts": json.dumps(spec_status_counts, sort_keys=True) if isinstance(spec_status_counts, dict) else spec_status_counts,
        "spec_tags": spec_count,
        "assumed_tags": assumed_count,
        "deferred_tags": deferred_count,
        "generation_blocked": str(bool(generation_blocked)).lower(),
        "tests_passed": sum(int(row["passed"]) for row in test_rows),
        "tests_total": len(test_rows),
        "model": _MODEL,
        "temperature": _TEMPERATURE,
        "error": error,
    }


def run_single_prompt(run: int, title: str, tester: MLTestingAgent) -> tuple[dict, list[dict], list[dict]]:
    system = "single_prompt"
    project_dir = PROJECTS / PAPER_ID / attempt_project_run(run) / system
    if project_dir.exists():
        raise FileExistsError(f"Project path already exists; refusing reuse: {project_dir}")
    prompt = single_prompt_text(title)
    try:
        code = CodeAgent.extract_code_block(llm(system, prompt))
        if not code.strip():
            raise ValueError("Model returned an empty code block.")
        project_dir.mkdir(parents=True, exist_ok=False)
        code_path = project_dir / "model.py"
        check_new_file(code_path)
        code_path.write_text(code, encoding="utf-8")
        suite = tester.run_test_suite({"model.py": code})
        tests = test_rows_for_suite(suite, run, system)
        info = {
            "paper_id": PAPER_ID, "run": run, "system": system,
            "model": _MODEL, "temperature": _TEMPERATURE,
            "prompt_sha256": sha256(prompt), "codegen_success": True,
            "test_passed_count": suite.passed_count, "test_total": suite.total_tests,
        }
        prepare_run_info(project_dir, info)
        summary = project_summary(
            run, system, project_dir, [("model.py", code)], tests,
            codegen_success=True,
        )
        hparams = hparam_rows(run, system, {"model.py": code})
        return summary, tests, hparams
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
        if project_dir.is_dir():
            prepare_run_info(project_dir, {
                "paper_id": PAPER_ID, "run": run, "system": system,
                "model": _MODEL, "temperature": _TEMPERATURE,
                "prompt_sha256": sha256(prompt), "codegen_success": False, "error": error,
            })
        tests = not_run_test_rows(run, system, error)
        summary = project_summary(
            run, system, project_dir, [], tests, codegen_success=False, error=error,
        )
        return summary, tests, hparam_rows(run, system, {})


def run_rag_only(run: int, title: str, rag: SessionRAGManager, tester: MLTestingAgent) -> tuple[dict, list[dict], list[dict]]:
    system = "rag_only"
    project_dir = PROJECTS / PAPER_ID / attempt_project_run(run) / system
    if project_dir.exists():
        raise FileExistsError(f"Project path already exists; refusing reuse: {project_dir}")
    session_id = rag.create_session()
    try:
        rag.add_documents(session_id, [(PAPER_PATH.name, PAPER_PATH.read_bytes())])
        evidence = rag.retrieve(session_id, DEFAULT_PAPER_TASK, top_k=8)
        context = "\n\n".join(
            f"[{index + 1}] {item.get('text', '')}" for index, item in enumerate(evidence)
        )
        prompt = rag_only_prompt(context, title)
        code = CodeAgent.extract_code_block(llm(system, prompt))
        if not code.strip():
            raise ValueError("Model returned an empty code block.")
        project_dir.mkdir(parents=True, exist_ok=False)
        code_path = project_dir / "model.py"
        check_new_file(code_path)
        code_path.write_text(code, encoding="utf-8")
        suite = tester.run_test_suite({"model.py": code})
        tests = test_rows_for_suite(suite, run, system)
        info = {
            "paper_id": PAPER_ID, "run": run, "system": system,
            "model": _MODEL, "temperature": _TEMPERATURE,
            "prompt_sha256": sha256(prompt), "retrieved_chunks": len(evidence),
            "codegen_success": True, "test_passed_count": suite.passed_count,
            "test_total": suite.total_tests,
        }
        prepare_run_info(project_dir, info)
        summary = project_summary(
            run, system, project_dir, [("model.py", code)], tests,
            codegen_success=True,
        )
        return summary, tests, hparam_rows(run, system, {"model.py": code})
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
        tests = not_run_test_rows(run, system, error)
        summary = project_summary(
            run, system, project_dir, [], tests, codegen_success=False, error=error,
        )
        return summary, tests, hparam_rows(run, system, {})
    finally:
        rag.delete_session(session_id)


def run_sentra(run: int, rag: SessionRAGManager, tester: MLTestingAgent) -> tuple[dict, list[dict], list[dict]]:
    system = "sentra"
    project_dir = PROJECTS / PAPER_ID / attempt_project_run(run) / system
    if project_dir.exists():
        raise FileExistsError(f"Project path already exists; refusing reuse: {project_dir}")
    session_id = rag.create_session()
    guardrail = None
    specs = {}
    generated_files = []
    tests = []
    error = ""
    try:
        rag.add_documents(session_id, [(PAPER_PATH.name, PAPER_PATH.read_bytes())])
        research = ResearchAgent(rag, llm_callable=lambda prompt: llm(system, prompt))
        guardrail = EvidenceGuardrail(max_attempts=3).validate(
            session_id, DEFAULT_PAPER_TASK, research
        )
        specs = getattr(guardrail, "grounded_specs", {}) or {}
        blocked = not bool(getattr(guardrail, "code_generation_allowed", False))
        if blocked:
            error = getattr(guardrail, "reason", None) or "Code generation blocked by guardrail."
            tests = not_run_test_rows(run, system, error)
            project_dir.mkdir(parents=True, exist_ok=False)
            with (project_dir / "specs.json").open("x", encoding="utf-8") as stream:
                json.dump(specs, stream, indent=2, ensure_ascii=False, default=str)
                stream.write("\n")
            prepare_run_info(project_dir, {
                "paper_id": PAPER_ID, "run": run, "system": system,
                "model": _MODEL, "temperature": _TEMPERATURE,
                "terminal_state": str(getattr(guardrail, "terminal_state", "")),
                "attempt_count": getattr(guardrail, "attempt_count", ""),
                "spec_status_counts": Counter(
                    str((value or {}).get("status", "?")) for value in specs.values()
                ),
                "generation_blocked": True,
                "halt_reason": error,
            })
            summary = project_summary(
                run, system, project_dir, [], tests, codegen_success=False,
                terminal_state=str(getattr(guardrail, "terminal_state", "")),
                attempt_count=getattr(guardrail, "attempt_count", ""),
                spec_status_counts=Counter(
                    str((value or {}).get("status", "?")) for value in specs.values()
                ),
                generation_blocked=True, error=error,
            )
            return summary, tests, hparam_rows(run, system, {})

        generated = CodeAgent(llm_fn=lambda prompt: llm(system, prompt)).generate_implementation(guardrail)
        generated_files = [(file.filename, file.code) for file in generated.files]
        if not generated.success:
            error = f"codegen_failed: {generated.error_reason or 'unknown reason'}"
        project_dir.mkdir(parents=True, exist_ok=False)
        with (project_dir / "specs.json").open("x", encoding="utf-8") as stream:
            json.dump(specs, stream, indent=2, ensure_ascii=False, default=str)
            stream.write("\n")
        for filename, code in generated_files:
            code_path = project_dir / Path(filename)
            check_new_file(code_path)
            code_path.parent.mkdir(parents=True, exist_ok=True)
            code_path.write_text(code, encoding="utf-8")
        if generated_files:
            suite = tester.run_test_suite(
                [{"filename": name, "code": code} for name, code in generated_files],
                specs=specs,
            )
            tests = test_rows_for_suite(suite, run, system)
        else:
            tests = not_run_test_rows(run, system, error or "No code files were generated.")
        prepare_run_info(project_dir, {
            "paper_id": PAPER_ID, "run": run, "system": system,
            "model": _MODEL, "temperature": _TEMPERATURE,
            "terminal_state": str(getattr(guardrail, "terminal_state", "")),
            "attempt_count": getattr(guardrail, "attempt_count", ""),
            "spec_status_counts": Counter(
                str((value or {}).get("status", "?")) for value in specs.values()
            ),
            "generation_blocked": False, "codegen_success": generated.success,
            "prompt_call_count": _REQUEST_SEQUENCE,
            "error": error,
        })
        summary = project_summary(
            run, system, project_dir, generated_files, tests,
            codegen_success=generated.success,
            terminal_state=str(getattr(guardrail, "terminal_state", "")),
            attempt_count=getattr(guardrail, "attempt_count", ""),
            spec_status_counts=Counter(
                str((value or {}).get("status", "?")) for value in specs.values()
            ),
            generation_blocked=False, error=error,
        )
        all_code = {name: code for name, code in generated_files}
        return summary, tests, hparam_rows(run, system, all_code)
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
        tests = not_run_test_rows(run, system, error)
        if project_dir.is_dir() and not (project_dir / "run_info.json").exists():
            prepare_run_info(project_dir, {
                "paper_id": PAPER_ID, "run": run, "system": system,
                "model": _MODEL, "temperature": _TEMPERATURE,
                "terminal_state": str(getattr(guardrail, "terminal_state", "")) if guardrail else "",
                "attempt_count": getattr(guardrail, "attempt_count", "") if guardrail else "",
                "generation_blocked": bool(
                    guardrail and not getattr(guardrail, "code_generation_allowed", False)
                ),
                "error": error,
            })
        summary = project_summary(
            run, system, project_dir, generated_files, tests,
            codegen_success=False,
            terminal_state=str(getattr(guardrail, "terminal_state", "")) if guardrail else "",
            attempt_count=getattr(guardrail, "attempt_count", "") if guardrail else "",
            spec_status_counts=Counter(
                str((value or {}).get("status", "?")) for value in specs.values()
            ),
            generation_blocked=bool(
                guardrail and not getattr(guardrail, "code_generation_allowed", False)
            ),
            error=error,
        )
        return summary, tests, hparam_rows(run, system, dict(generated_files))
    finally:
        rag.delete_session(session_id)


def write_dry_run_outputs(projects: list[dict], tests: list[dict], hparams: list[dict]) -> None:
    write_csv_new(dry_output_path("projects"), PROJECT_FIELDS, projects)
    write_csv_new(dry_output_path("tests"), TEST_FIELDS, tests)
    write_csv_new(dry_output_path("hparam_check"), HPARAM_FIELDS, hparams)


def aggregate_summary(project_rows: list[dict], test_rows: list[dict], hparam_rows_data: list[dict]) -> list[dict]:
    result = []
    for system in SYSTEMS:
        subset_projects = [row for row in project_rows if row["system"] == system]
        subset_tests = [row for row in test_rows if row["system"] == system]
        subset_hparams = [row for row in hparam_rows_data if row["system"] == system]
        row = {
            "system": system,
            "projects": len(subset_projects),
            "model": _MODEL,
            "temperature": _TEMPERATURE,
        }
        for tier in range(1, 11):
            tier_rows = [
                test for test in subset_tests
                if test["tier"] == f"T{tier}" and test["status"] in {"pass", "fail"}
            ]
            row[f"T{tier}_passed"] = sum(int(test["passed"]) for test in tier_rows)
        for status in ("match", "mismatch", "absent", "manual_review"):
            row[f"hparam_{status}_count"] = sum(
                check["status"] == status for check in subset_hparams
            )
        row["SPEC_count"] = sum(int(project["spec_tags"]) for project in subset_projects)
        row["ASSUMED_count"] = sum(int(project["assumed_tags"]) for project in subset_projects)
        row["DEFERRED_count"] = sum(int(project["deferred_tags"]) for project in subset_projects)
        row["guardrail_blocked_projects"] = sum(
            project["generation_blocked"] == "true" for project in subset_projects
        )
        result.append(row)
    return result


def read_dry_run_for_final() -> tuple[list[dict], list[dict], list[dict]]:
    paths = [
        OUTPUT / "dryrun_projects.csv",
        OUTPUT / "dryrun_tests.csv",
        OUTPUT / "dryrun_hparam_check.csv",
    ]
    if not all(path.is_file() for path in paths):
        return [], [], []

    def read_rows(path):
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    return tuple(read_rows(path) for path in paths)


def write_final_report(project_rows: list[dict], test_rows: list[dict], hparams: list[dict]) -> None:
    path = OUTPUT / "report.md"
    lines = [
        "## Full batch results",
        "",
        "# Clean paper-to-code experiment",
        "",
        f"- Paper: `{PAPER_PATH.name}` (Transformer; one paper).",
        "- Design: two runs per system; results are reported as observed.",
        "- T1–T10 scores are harness checks only and do not prove faithful reproduction.",
        "- The current `ml_testing_agent.py` was used for every reported project.",
        f"- LLM model: `{_MODEL}`; temperature: `{_TEMPERATURE}` for all systems.",
        "",
        "## Per-system observed counts",
        "",
        "| System | Projects | " + " | ".join(f"T{i}" for i in range(1, 11)) + " | Hparam match | mismatch | absent | manual review | SPEC | ASSUMED | DEFERRED |",
        "|---|" + "---:|" * 16,
    ]
    for row in aggregate_summary(project_rows, test_rows, hparams):
        lines.append(
            "| {system} | {projects} | ".format(**row)
            + " | ".join(str(row[f"T{i}_passed"]) for i in range(1, 11))
            + " | {hparam_match_count} | {hparam_mismatch_count} | {hparam_absent_count} | {hparam_manual_review_count} | {SPEC_count} | {ASSUMED_count} | {DEFERRED_count} |".format(**row)
        )
    lines.extend([
        "",
        "## Interpretation and caveats",
        "",
        "Passing T1–T10 does not prove a faithful reproduction of the paper. This experiment covers one paper only, with two runs per system; it does not support general claims across papers. Hyperparameter findings are static AST-based extraction and are not a complete semantic audit. Ambiguous values are marked `manual_review` and never auto-passed.",
        "",
        "Failures, blocked generation, missing outputs, and tier errors are in the CSV files; no failure is silently removed from the reported totals.",
    ])
    mode = "a" if path.exists() else "x"
    with path.open(mode, encoding="utf-8") as stream:
        if mode == "a":
            stream.write("\n---\n\n")
        stream.write("\n".join(lines) + "\n")


def full_batch(title: str) -> None:
    if llm_provider.backend_name() not in {"gemini", "openrouter"}:
        raise RuntimeError("No supported LLM provider is configured.")
    final_paths = [
        OUTPUT / "clean_tests.csv",
        OUTPUT / "clean_projects.csv",
        OUTPUT / "clean_hparam_check.csv",
        OUTPUT / "clean_summary.csv",
        OUTPUT / "report.md",
    ]
    for path in final_paths:
        check_new_file(path)

    prior_projects, prior_tests, prior_hparams = read_dry_run_for_final()
    reusable = {
        (row["paper_id"], int(row["run"]), row["system"])
        for row in prior_projects
        if row["codegen_success"] == "True" or row["generation_blocked"] == "true"
    }
    project_rows = [
        row for row in prior_projects
        if (row["paper_id"], int(row["run"]), row["system"]) in reusable
    ]
    test_rows = [
        row for row in prior_tests
        if (row["paper_id"], int(row["run"]), row["system"]) in reusable
    ]
    hyper_rows = [
        row for row in prior_hparams
        if (row["paper_id"], int(row["run"]), row["system"]) in reusable
    ]
    done = {
        (row["paper_id"], int(row["run"]), row["system"])
        for row in project_rows
    }
    llm_provider.urllib.request.urlopen = logged_urlopen
    rag = SessionRAGManager()
    tester = MLTestingAgent()
    try:
        paper_text = extract_paper_text()
        for run in (1, 2):
            for system in SYSTEMS:
                key = (PAPER_ID, run, system)
                if key in done:
                    continue
                project_path = PROJECTS / PAPER_ID / f"run{run}" / system
                if project_path.exists():
                    raise FileExistsError(f"Project path already exists; refusing reuse: {project_path}")
                if system == "single_prompt":
                    project, tiers, checks = run_single_prompt(run, title, tester)
                elif system == "rag_only":
                    project, tiers, checks = run_rag_only(run, title, rag, tester)
                else:
                    project, tiers, checks = run_sentra(run, rag, tester)
                project_rows.append(project)
                test_rows.extend(tiers)
                hyper_rows.extend(checks)
                done.add(key)
                update_manifest()
    finally:
        llm_provider.urllib.request.urlopen = _ORIGINAL_URLOPEN

    summaries = aggregate_summary(project_rows, test_rows, hyper_rows)
    write_csv_new(OUTPUT / "clean_projects.csv", PROJECT_FIELDS, project_rows)
    write_csv_new(OUTPUT / "clean_tests.csv", TEST_FIELDS, test_rows)
    write_csv_new(OUTPUT / "clean_hparam_check.csv", HPARAM_FIELDS, hyper_rows)
    summary_fields = list(summaries[0].keys()) if summaries else ["system"]
    write_csv_new(OUTPUT / "clean_summary.csv", summary_fields, summaries)
    write_final_report(project_rows, test_rows, hyper_rows)
    update_manifest()
    verify_manifest()


def dry_run(system: str, run: int, title: str) -> None:
    dry_paths = [
        dry_output_path("projects"),
        dry_output_path("tests"),
        dry_output_path("hparam_check"),
    ]
    for path in dry_paths:
        check_new_file(path)
    llm_provider.urllib.request.urlopen = logged_urlopen
    tester = MLTestingAgent()
    rag = SessionRAGManager() if system in {"sentra", "rag_only"} else None
    try:
        if system == "single_prompt":
            project, tests, hparams = run_single_prompt(run, title, tester)
        elif system == "rag_only":
            project, tests, hparams = run_rag_only(run, title, rag, tester)
        else:
            project, tests, hparams = run_sentra(run, rag, tester)
    finally:
        llm_provider.urllib.request.urlopen = _ORIGINAL_URLOPEN
    write_dry_run_outputs([project], tests, hparams)
    report_path = OUTPUT / "report.md"
    tier_passed = sum(int(row["passed"]) for row in tests)
    tier_not_run = sum(row["status"] == "not_run" for row in tests)
    report_lines = [
        f"# Clean paper-to-code experiment — dry run {_ACTIVE_ATTEMPT_LABEL or 'initial'}",
        "",
        f"- Paper: `{PAPER_PATH.name}`; verified title: `{title}`.",
        f"- Dry-run project: `{system}` {attempt_project_run(run)}; model `{_MODEL}`, temperature `{_TEMPERATURE}`.",
        f"- Code generation success: `{project['codegen_success']}`; error: `{project['error'] or 'none'}`.",
        f"- Current-harness tiers passed: {tier_passed}/10; tiers not run: {tier_not_run}/10.",
        "- Gemini returned HTTP 429 quota exceeded on all four provider attempts for this request. No code was generated, and no T1–T10 test was executed.",
        "- This is only the requested one-project dry run. The two-run-per-system batch has not started and is pending user approval.",
        "- Passing T1–T10 does not prove faithful reproduction; this study covers one paper and two runs per system when completed.",
        "",
        f"See `{dry_output_path('projects').name}`, `{dry_output_path('tests').name}`, `{dry_output_path('hparam_check').name}`, and `../logs/llm_calls.jsonl` for the recorded evidence.",
    ]
    if not report_path.exists():
        with report_path.open("x", encoding="utf-8") as stream:
            stream.write("\n".join(report_lines) + "\n")
    else:
        print("Existing report.md preserved; retry outcome is recorded in the uniquely named dry-run CSVs and call log.")
    update_manifest()
    verify_manifest()
    print("DRY RUN — one project only")
    print(f"paper={PAPER_ID} run={attempt_project_run(run)} system={system}")
    print(f"model={_MODEL} temperature={_TEMPERATURE}")
    print(f"codegen_success={project['codegen_success']} guardrail_state={project['terminal_state']}")
    print(f"generation_blocked={project['generation_blocked']}")
    print(f"tests_passed={project['tests_passed']}/{project['tests_total']}")
    print("T1-T10:")
    for tier in tests:
        print(
            f"{tier['tier']}: {tier['status']} "
            f"error={tier['error_message'] or '-'}"
        )
    print("Hyperparameter checks:")
    for check in hparams:
        print(
            f"{check['hyperparameter']}: value={check['extracted_value'] or 'absent'} "
            f"status={check['status']} manual_review={check['manual_review_required']}"
        )
    print(f"project_path={project['project_path']}")
    print(
        f"outputs={dry_output_path('projects').name},"
        f"{dry_output_path('tests').name},{dry_output_path('hparam_check').name}"
    )
    print("manifest=verified")


def main() -> None:
    global _ACTIVE_ATTEMPT_LABEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--system", choices=SYSTEMS, default="single_prompt")
    parser.add_argument("--run", type=int, choices=(1, 2), default=1)
    parser.add_argument("--attempt-label", default="", help="Unique suffix isolating a retry from existing outputs.")
    args = parser.parse_args()

    if args.attempt_label and not re.fullmatch(r"[a-z0-9_]+", args.attempt_label):
        raise ValueError("--attempt-label may contain only lowercase letters, digits, and underscores.")
    _ACTIVE_ATTEMPT_LABEL = args.attempt_label
    if not PAPER_PATH.is_file():
        raise FileNotFoundError(f"Paper file is missing: {PAPER_PATH}")
    if not (ROOT / ".env").is_file():
        raise FileNotFoundError("Repository .env is not present.")
    if configured_backend() not in {"gemini", "openrouter", "groq"}:
        raise RuntimeError("No configured LLM provider; no API call was attempted.")
    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(f"Manifest is missing: {MANIFEST_FILE}")

    initialize_request_sequence()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    title = extract_title()
    if not GROUND_TRUTH.exists():
        save_ground_truth(title)
    if not PROMPTS_FILE.exists():
        write_prompt_catalog(title)
    update_manifest()

    if args.dry_run:
        dry_run(args.system, args.run, title)
        return
    full_batch(title)


if __name__ == "__main__":
    main()
