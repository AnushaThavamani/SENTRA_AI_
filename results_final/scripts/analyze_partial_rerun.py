import ast
import csv
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results_final"
CODEGEN = FINAL / "02_codegen"
GUARDRAIL = FINAL / "04_guardrail"
ANNOTATION = FINAL / "06_annotation"
SOURCE_RESULTS = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED = {
    "transformer": {
        "layers": 6,
        "d_model": 512,
        "heads": 8,
        "d_ff": 2048,
        "dropout": 0.1,
    },
    "resnet": {
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "lr": 0.1,
        "batch_size": 256,
    },
    "gcn": {
        "hidden_units": 16,
        "dropout": 0.5,
        "weight_decay": 5e-4,
        "lr": 0.01,
        "layers": 2,
    },
}

ALIASES = {
    "layers": ("num_layers", "n_layers", "num_layer", "layers", "nlayer"),
    "d_model": ("d_model", "model_dim", "embed_dim", "embedding_dim"),
    "heads": ("num_heads", "n_heads", "nhead", "heads", "attention_heads", "h"),
    "d_ff": ("d_ff", "dim_feedforward", "feedforward_dim", "ffn_dim"),
    "dropout": ("dropout", "dropout_rate", "p_dropout"),
    "momentum": ("momentum",),
    "weight_decay": ("weight_decay", "weightdecay", "wd"),
    "lr": ("lr", "learning_rate"),
    "batch_size": ("batch_size", "batchsize"),
    "hidden_units": ("hidden_units", "hidden_dim", "hidden", "nhid"),
}


def csv_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv_exclusive(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_python_project(project_dir):
    files = sorted(project_dir.rglob("*.py"))
    return {str(path.relative_to(project_dir)): path.read_text(encoding="utf-8") for path in files}


def literal_value(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = literal_value(node.operand)
            if isinstance(value, (int, float)):
                return -value if isinstance(node.op, ast.USub) else value
        return None


def collect_hparam_candidates(files, paper):
    aliases = {key: {item.lower() for item in values} for key, values in ALIASES.items()}
    candidates = {key: [] for key in EXPECTED[paper]}
    preferred_class = {
        "transformer": ("transformer",),
        "resnet": ("resnet",),
        "gcn": ("gcn",),
    }[paper]

    def add(name, value, source, rank):
        lowered = name.lower()
        for key in candidates:
            if lowered in aliases.get(key, set()) and value is not None:
                candidates[key].append((rank, source, value))

    for filename, code in files.items():
        try:
            tree = ast.parse(code, filename=filename)
        except SyntaxError:
            continue

        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value_node = node.value
                value = literal_value(value_node) if value_node else None
                for target in targets:
                    if isinstance(target, ast.Name):
                        add(target.id, value, f"{filename}:{node.lineno}:assignment", 2)

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                is_preferred = any(token in node.name.lower() for token in preferred_class)
                rank = 0 if is_preferred else 3
                for method in node.body:
                    if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if method.name == "__init__":
                        positional = list(method.args.posonlyargs) + list(method.args.args)
                        defaults = method.args.defaults
                        offset = len(positional) - len(defaults)
                        for index, default in enumerate(defaults):
                            arg = positional[offset + index]
                            add(arg.arg, literal_value(default),
                                f"{filename}:{default.lineno}:init_default:{node.name}.{arg.arg}", rank)
                        for arg, default in zip(method.args.kwonlyargs, method.args.kw_defaults):
                            if default is not None:
                                add(arg.arg, literal_value(default),
                                    f"{filename}:{default.lineno}:init_default:{node.name}.{arg.arg}", rank)

            if isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg:
                        add(keyword.arg, literal_value(keyword.value),
                            f"{filename}:{keyword.lineno}:call_keyword:{keyword.arg}", 1)

    output = {}
    for key, options in candidates.items():
        if options:
            rank, source, value = sorted(options, key=lambda item: (item[0], item[1]))[0]
            output[key] = (value, source)
        else:
            output[key] = (None, "")
    return output


def equal_numeric(actual, expected):
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-12)


def count_passed(test_rows):
    return sum(int(row.get("passed") or 0) for row in test_rows)


def get_test_totals(test_rows):
    counts = Counter()
    for row in test_rows:
        key = (row["paper"], str(row["run"]), row["system"])
        counts[key] += int(row.get("passed") or 0)
    return counts


def test_result_rows(suite, paper, run, system, harness, condition):
    output = []
    for test in suite.results:
        output.append({
            "paper_id": paper,
            "run": run,
            "system": system,
            "harness": harness,
            "condition": condition,
            "test_id": test.test_id,
            "name": test.name,
            "passed": int(test.passed),
            "error": test.error_message or "",
        })
    return output


def main():
    destinations = [
        CODEGEN / "clean_tests.csv",
        CODEGEN / "clean_projects.csv",
        CODEGEN / "clean_hparam_check.csv",
        CODEGEN / "clean_summary.csv",
        CODEGEN / "report.md",
        GUARDRAIL / "guardrail_ablation.csv",
        GUARDRAIL / "report.md",
        ANNOTATION / "report.md",
    ]
    for destination in destinations:
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {destination}")

    partial_results_path = SOURCE_RESULTS / "pipeline_results_orig.csv"
    partial_tests_path = SOURCE_RESULTS / "pipeline_tests_orig_currentharness.csv"
    old_harness_path = SOURCE_RESULTS / "backup_ml_testing_agent.py"
    if not partial_results_path.is_file() or not partial_tests_path.is_file():
        raise FileNotFoundError("Required partial Phase B CSV files are not present.")
    if not old_harness_path.is_file():
        raise FileNotFoundError("Saved pre-change MLTestingAgent backup is not present.")

    partial_results = csv_rows(partial_results_path)
    current_tests = csv_rows(partial_tests_path)
    test_rows = [
        {
            "paper_id": row["paper"],
            "run": row["run"],
            "system": row["system"],
            "harness": "current",
            "condition": "phase_b_saved_result",
            "test_id": row["test_id"],
            "name": row["name"],
            "passed": int(row.get("passed") or 0),
            "error": row.get("error", ""),
        }
        for row in current_tests
    ]

    spec = importlib.util.spec_from_file_location("sentra_old_ml_testing_agent", old_harness_path)
    if spec is None or spec.loader is None:
        raise ImportError("Could not load the saved pre-change test harness.")
    old_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old_module
    spec.loader.exec_module(old_module)
    old_tester = old_module.MLTestingAgent()

    project_rows = []
    old_test_rows = []
    current_project_keys = sorted({
        (row["paper"], str(row["run"]), row["system"])
        for row in partial_results
    })
    for paper, run, system in current_project_keys:
        system_dir = {
            "SENTRA-AI": "sentra",
            "Single-prompt": "single_prompt",
            "RAG-only": "rag_only",
        }[system]
        project_dir = ROOT / "pipeline_runs_orig" / paper / f"run{run}" / system_dir
        files = read_python_project(project_dir) if project_dir.is_dir() else {}
        specs_path = project_dir / "specs.json"
        specs_data = json.loads(specs_path.read_text(encoding="utf-8")) if specs_path.is_file() else None
        current_project_tests = [
            row for row in current_tests
            if row["paper"] == paper and str(row["run"]) == run and row["system"] == system
        ]
        result_row = next(
            row for row in partial_results
            if row["paper"] == paper and str(row["run"]) == run and row["system"] == system
        )
        project_rows.append({
            "paper_id": paper,
            "run": run,
            "system": system,
            "project_path": str(project_dir.relative_to(ROOT)),
            "python_files": len(files),
            "specs_available": str(specs_path.is_file()).lower(),
            "phase_b_result_row_available": "true",
            "current_harness_tests": len(current_project_tests),
            "codegen_success": result_row.get("codegen_success", ""),
            "error": result_row.get("error", ""),
        })
        if not files:
            old_test_rows.append({
                "paper_id": paper,
                "run": run,
                "system": system,
                "harness": "backup",
                "condition": "same_project",
                "test_id": "SUITE_ERROR",
                "name": "No Python project files",
                "passed": 0,
                "error": "No Python files were saved in the project directory.",
            })
            continue
        try:
            suite = old_tester.run_test_suite(files, specs=specs_data)
            old_test_rows.extend(
                test_result_rows(suite, paper, run, system, "backup", "same_project")
            )
        except Exception as exc:
            old_test_rows.append({
                "paper_id": paper,
                "run": run,
                "system": system,
                "harness": "backup",
                "condition": "same_project",
                "test_id": "SUITE_ERROR",
                "name": "Harness execution error",
                "passed": 0,
                "error": f"{type(exc).__name__}: {exc}",
            })
    test_rows.extend(old_test_rows)

    anomaly_dir = ROOT / "pipeline_runs" / "transformer" / "run1" / "sentra"
    anomaly_files = read_python_project(anomaly_dir) if anomaly_dir.is_dir() else {}
    anomaly_specs = anomaly_dir / "specs.json"
    if anomaly_files:
        current_module = __import__("app.testing.ml_testing_agent", fromlist=["MLTestingAgent"])
        current_tester = current_module.MLTestingAgent()
        suite = current_tester.run_test_suite(anomaly_files, specs=None)
        test_rows.extend(
            test_result_rows(
                suite, "transformer", "1", "SENTRA-AI", "current",
                "anomaly_retest_without_specs",
            )
        )

    clean_projects = []
    for paper in ("transformer", "resnet", "gcn"):
        for run in range(1, 4):
            for system, system_dir in (
                ("SENTRA-AI", "sentra"),
                ("Single-prompt", "single_prompt"),
                ("RAG-only", "rag_only"),
            ):
                path = ROOT / "pipeline_runs_orig" / paper / f"run{run}" / system_dir
                existing = path.is_dir()
                matching = [
                    row for row in partial_results
                    if row["paper"] == paper and str(row["run"]) == str(run) and row["system"] == system
                ]
                clean_projects.append({
                    "paper_id": paper,
                    "run": run,
                    "system": system,
                    "project_path": str(path.relative_to(ROOT)),
                    "directory_exists": str(existing).lower(),
                    "python_files": len(read_python_project(path)) if existing else 0,
                    "result_row_exists": str(bool(matching)).lower(),
                    "status": "saved_partial_run" if matching else "not_generated_in_interrupted_phase_b",
                })

    hparam_rows = []
    for paper, run, system in current_project_keys:
        system_dir = {
            "SENTRA-AI": "sentra",
            "Single-prompt": "single_prompt",
            "RAG-only": "rag_only",
        }[system]
        project_dir = ROOT / "pipeline_runs_orig" / paper / f"run{run}" / system_dir
        files = read_python_project(project_dir) if project_dir.is_dir() else {}
        extracted = collect_hparam_candidates(files, paper)
        for name, expected in EXPECTED[paper].items():
            actual, source = extracted[name]
            hparam_rows.append({
                "paper_id": paper,
                "run": run,
                "system": system,
                "hyperparameter": name,
                "extracted_value": "" if actual is None else actual,
                "paper_value": expected,
                "matched": str(equal_numeric(actual, expected)).lower(),
                "extraction_source": source,
            })

    guardrail_source = csv_rows(SOURCE_RESULTS / "pipeline_results_newpapers.csv")
    vit_rows = [
        row for row in guardrail_source
        if row.get("system") == "SENTRA-AI"
        and row.get("guardrail_state", "").endswith("UNRESOLVED")
    ]
    guardrail_rows = []
    for row in vit_rows:
        guardrail_rows.append({
            "target_paper": "vit",
            "run": row["run"],
            "system": row["system"],
            "terminal_state": row["guardrail_state"],
            "attempt_count": row["guardrail_attempts"],
            "spec_status_counts": row["spec_status_counts"],
            "unresolved_requirement_fields": "not_recorded",
            "halt_reason": "not_recorded",
            "reason_available": "false",
            "same_unresolved_halt_in_original_run": "not_assessed",
            "source": "results/pipeline_results_newpapers.csv",
        })
    orig_sentra = [
        row for row in partial_results
        if row.get("system") == "SENTRA-AI"
    ]
    for row in orig_sentra:
        unresolved = row.get("guardrail_state", "").endswith("UNRESOLVED")
        guardrail_rows.append({
            "target_paper": row["paper"],
            "run": row["run"],
            "system": row["system"],
            "terminal_state": row.get("guardrail_state", ""),
            "attempt_count": row.get("guardrail_attempts", ""),
            "spec_status_counts": row.get("spec_status_counts", ""),
            "unresolved_requirement_fields": "not_recorded",
            "halt_reason": "not_recorded",
            "reason_available": "false",
            "same_unresolved_halt_in_original_run": str(unresolved).lower(),
            "source": "results/pipeline_results_orig.csv",
        })

    before_after = {}
    for row in current_tests:
        key = (row["paper"], str(row["run"]), row["system"])
        before_after.setdefault(key, {"current": 0, "current_total": 0})
        before_after[key]["current"] += int(row.get("passed") or 0)
        before_after[key]["current_total"] += 1
    for row in old_test_rows:
        key = (row["paper_id"], str(row["run"]), row["system"])
        before_after.setdefault(key, {"current": 0, "current_total": 0})
        before_after[key]["backup"] = before_after[key].get("backup", 0) + int(row.get("passed") or 0)
        before_after[key]["backup_total"] = before_after[key].get("backup_total", 0) + (
            0 if row["test_id"] == "SUITE_ERROR" else 1
        )
    changed = [
        key for key, value in before_after.items()
        if "backup" in value and value["current"] != value["backup"]
    ]

    anomaly_current_rows = [
        row for row in test_rows
        if row["condition"] == "anomaly_retest_without_specs"
    ]
    anomaly_passed = count_passed(anomaly_current_rows)
    historical_rows = csv_rows(SOURCE_RESULTS / "pipeline_tests_3repeat.csv")
    historical_anomaly = [
        row for row in historical_rows
        if row.get("paper") == "transformer"
        and str(row.get("run")) == "1"
        and row.get("system") == "SENTRA-AI"
    ]
    historical_passed = count_passed(historical_anomaly)

    phase_f_inputs = [
        SOURCE_RESULTS / "labeling_set1_rerun_LABELED_by_claude.xlsx",
        SOURCE_RESULTS / "labeling_set2_LABELED_by_claude.xlsx",
    ]
    phase_f_available = all(path.is_file() for path in phase_f_inputs)

    total_target_projects = 3 * 3 * 3
    phase_b_project_count = len(current_project_keys)
    phase_b_result_rows = len(partial_results)
    hparam_matched = sum(row["matched"] == "true" for row in hparam_rows)
    hparam_total = len(hparam_rows)
    old_passed_total = sum(int(row["passed"]) for row in old_test_rows)
    old_total_tests = sum(row["test_id"] != "SUITE_ERROR" for row in old_test_rows)
    current_passed_total = sum(int(row.get("passed") or 0) for row in current_tests)

    summary_rows = [
        {"phase": "B", "metric": "completed_project_rows", "value": phase_b_result_rows,
         "evidence": "results/pipeline_results_orig.csv", "status": "partial; no new model calls made"},
        {"phase": "B", "metric": "target_project_count", "value": total_target_projects,
         "evidence": "3 papers x 3 runs x 3 systems", "status": "requested scope"},
        {"phase": "B", "metric": "saved_project_coverage", "value": f"{phase_b_project_count}/{total_target_projects}",
         "evidence": "clean_projects.csv", "status": "partial"},
        {"phase": "C", "metric": "same_project_comparisons", "value": len(before_after),
         "evidence": "clean_tests.csv", "status": "partial; only interrupted-run projects exist"},
        {"phase": "C", "metric": "projects_with_changed_pass_count", "value": len(changed),
         "evidence": "clean_tests.csv", "status": "computed from current and backup harness results"},
        {"phase": "C", "metric": "current_harness_test_passes", "value": current_passed_total,
         "evidence": "results/pipeline_tests_orig_currentharness.csv", "status": "saved partial tests"},
        {"phase": "C", "metric": "backup_harness_test_passes", "value": old_passed_total,
         "evidence": "clean_tests.csv", "status": "same saved code, available projects"},
        {"phase": "C", "metric": "backup_harness_test_count", "value": old_total_tests,
         "evidence": "clean_tests.csv", "status": "same saved code, available projects"},
        {"phase": "D", "metric": "historical_run1_passes", "value": historical_passed,
         "evidence": "results/pipeline_tests_3repeat.csv", "status": "source result"},
        {"phase": "D", "metric": "current_no_specs_retest_passes", "value": anomaly_passed,
         "evidence": "clean_tests.csv", "status": "original specs unavailable"},
        {"phase": "D", "metric": "original_specs_available", "value": str(anomaly_specs.is_file()).lower(),
         "evidence": str(anomaly_dir.relative_to(ROOT)), "status": "no reconstruction attempted"},
        {"phase": "E", "metric": "saved_vit_unresolved_runs", "value": len(vit_rows),
         "evidence": "results/pipeline_results_newpapers.csv", "status": "reason and unresolved fields not recorded"},
        {"phase": "E", "metric": "available_original_sentra_runs", "value": len(orig_sentra),
         "evidence": "results/pipeline_results_orig.csv", "status": "partial run only"},
        {"phase": "F", "metric": "requested_annotator_workbooks_available", "value": str(phase_f_available).lower(),
         "evidence": "results/*LABELED_by_claude.xlsx", "status": "agreement not computed"},
        {"phase": "G", "metric": "hyperparameter_values_matched", "value": hparam_matched,
         "evidence": "clean_hparam_check.csv", "status": "available projects only"},
        {"phase": "G", "metric": "hyperparameter_values_checked", "value": hparam_total,
         "evidence": "clean_hparam_check.csv", "status": "available projects only"},
    ]

    test_fields = [
        "paper_id", "run", "system", "harness", "condition", "test_id", "name", "passed", "error"
    ]
    project_fields = [
        "paper_id", "run", "system", "project_path", "directory_exists", "python_files",
        "result_row_exists", "status",
    ]
    hparam_fields = [
        "paper_id", "run", "system", "hyperparameter", "extracted_value", "paper_value",
        "matched", "extraction_source",
    ]
    summary_fields = ["phase", "metric", "value", "evidence", "status"]
    guardrail_fields = [
        "target_paper", "run", "system", "terminal_state", "attempt_count",
        "spec_status_counts", "unresolved_requirement_fields", "halt_reason",
        "reason_available", "same_unresolved_halt_in_original_run", "source",
    ]

    write_csv_exclusive(CODEGEN / "clean_tests.csv", test_fields, test_rows)
    write_csv_exclusive(CODEGEN / "clean_projects.csv", project_fields, clean_projects)
    write_csv_exclusive(CODEGEN / "clean_hparam_check.csv", hparam_fields, hparam_rows)
    write_csv_exclusive(CODEGEN / "clean_summary.csv", summary_fields, summary_rows)
    write_csv_exclusive(GUARDRAIL / "guardrail_ablation.csv", guardrail_fields, guardrail_rows)

    report_codegen = f"""# Code-generation and harness continuation

## Status

Phase B remains incomplete. The interrupted run left {phase_b_result_rows} project result rows covering {phase_b_project_count} of {total_target_projects} intended project slots. It contains only Transformer run 1 and run 2. No new code-generation calls were made in this continuation: the configured backend is Gemini, while the current session rules require Qwen through OpenRouter. The OpenRouter credential was not available; no credential value was read or printed.

Phase C used the saved pre-change tester module on each available saved project and compared pass counts with the current-harness rows already saved for those same projects. The comparison covered {len(before_after)} projects; {len(changed)} pass counts differed. See `clean_tests.csv` and `clean_summary.csv` for the per-test results.

Phase D: the historical Transformer/SENTRA-AI run 1 entry records {historical_passed} passing tests. The saved source project has no `specs.json`, so the original specs could not be reconstructed. A current-harness retest without specs recorded {anomaly_passed} passing tests; this does not establish which original condition would reproduce the historical score.

Phase G parsed Python AST defaults, top-level assignments, and call keyword values for projects that exist in the interrupted output. {hparam_matched} of {hparam_total} available extracted checks matched the specified paper values. ResNet and GCN projects were not generated in the interrupted run, so they have no AST checks here.

## Failures and limits

- The first local analysis attempt failed before writing outputs with `ModuleNotFoundError: No module named 'app'`. The retry uses the repository root on the import path; no LLM call was made by either attempt.
- Phase B is blocked until OpenRouter is configured for the required Qwen model. Existing Gemini-produced partial files were left untouched and are not mixed with any new model run.
- Phase C only covers projects already saved from the interrupted run; it is not the requested full three-paper comparison.
- Phase D lacks the original run's saved specifications.
- Phase G covers only Transformer run 1 and run 2 projects. No missing projects or values were inferred.
"""
    report_guardrail = f"""# Guardrail halt audit

The saved new-paper result CSV contains {len(vit_rows)} ViT/SENTRA-AI unresolved runs. The records report the terminal state, attempt count, and supported-specification count, but do not record the unresolved requirement field names or the halt reason. No saved run logs were available to recover those details.

The partial original-paper run contains {len(orig_sentra)} SENTRA-AI records. None of the available records has the same unresolved terminal state. This is limited to the partial Transformer-only rerun and is not evidence about the unrun ResNet or GCN slots.

`guardrail_ablation.csv` records the available facts and explicitly marks unavailable fields. It is an audit of existing evidence, not a new guardrail ablation experiment.
"""
    report_annotation = """# Rules-versus-LLM label agreement

**Status: PENDING SOURCE WORKBOOKS.**

The two requested files, `labeling_set1_rerun_LABELED_by_claude.xlsx` and `labeling_set2_LABELED_by_claude.xlsx`, were not present under `results/`. Blinded and master workbooks exist, but they are not treated as equivalent to the specifically requested LLM-annotator label files. No rows were matched and no agreement, confusion matrix, or Cohen's kappa was computed. No labels were generated or simulated.
"""
    for destination, content in (
        (CODEGEN / "report.md", report_codegen),
        (GUARDRAIL / "report.md", report_guardrail),
        (ANNOTATION / "report.md", report_annotation),
    ):
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing report: {destination}")
        destination.write_text(content, encoding="utf-8")

    manifest_path = FINAL / "MANIFEST.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError("results_final/MANIFEST.csv is missing.")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        existing_manifest = list(csv.DictReader(stream))
    known_paths = {row["path"] for row in existing_manifest}
    all_files = [
        FINAL / "README_LAYOUT.md",
        manifest_path,
        FINAL / "HANDOFF.md",
        Path(__file__).resolve(),
        CODEGEN / "clean_tests.csv",
        CODEGEN / "clean_projects.csv",
        CODEGEN / "clean_hparam_check.csv",
        CODEGEN / "clean_summary.csv",
        CODEGEN / "report.md",
        GUARDRAIL / "guardrail_ablation.csv",
        GUARDRAIL / "report.md",
        ANNOTATION / "report.md",
    ]
    additions = []
    for path in all_files:
        relative = path.relative_to(FINAL).as_posix()
        if relative in known_paths:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Manifest target does not exist: {path}")
        created_at = datetime.fromtimestamp(path.stat().st_ctime, timezone.utc).isoformat()
        if path == manifest_path:
            producer = "manual_setup"
            task = "scaffold"
            description = "Manifest index"
        elif path == FINAL / "README_LAYOUT.md":
            producer = "manual_setup"
            task = "scaffold"
            description = "Fixed output layout"
        elif path == FINAL / "HANDOFF.md":
            producer = "manual_setup"
            task = "scaffold"
            description = "Task handoff marker"
        elif path == Path(__file__).resolve():
            producer = "manual_setup"
            task = "continuation"
            description = "Non-LLM analysis script for available Phase B-G evidence"
        else:
            producer = "scripts/analyze_partial_rerun.py"
            task = "phase_continuation"
            description = path.name
        additions.append({
            "task": task,
            "path": relative,
            "description": description,
            "produced_by_script": producer,
            "created_at": created_at,
        })

    with manifest_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["task", "path", "description", "produced_by_script", "created_at"],
        )
        writer.writerows(additions)

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        verified_manifest = list(csv.DictReader(stream))
    manifest_paths = [row["path"] for row in verified_manifest]
    missing_manifest_entries = [
        path.relative_to(FINAL).as_posix()
        for path in all_files
        if path.is_file() and path.relative_to(FINAL).as_posix() not in manifest_paths
    ]
    missing_files = [
        row["path"] for row in verified_manifest
        if not (FINAL / Path(row["path"])).is_file()
    ]
    if missing_manifest_entries or missing_files:
        raise RuntimeError(
            f"Manifest verification failed: unlisted={missing_manifest_entries}; "
            f"missing_files={missing_files}"
        )
    print(f"phase_b_rows={phase_b_result_rows}")
    print(f"phase_b_projects={phase_b_project_count}/{total_target_projects}")
    print(f"phase_c_compared_projects={len(before_after)}")
    print(f"phase_c_changed_projects={len(changed)}")
    print(f"phase_d_historical_passes={historical_passed}")
    print(f"phase_d_current_no_specs_passes={anomaly_passed}")
    print(f"phase_e_vit_unresolved_runs={len(vit_rows)}")
    print(f"phase_g_matches={hparam_matched}/{hparam_total}")
    print(f"manifest_entries={len(verified_manifest)}")
    print("manifest_verification=passed")


if __name__ == "__main__":
    main()
