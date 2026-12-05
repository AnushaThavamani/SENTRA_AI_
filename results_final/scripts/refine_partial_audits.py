import csv
import importlib.util
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results_final"
CODEGEN = FINAL / "02_codegen"
PROVENANCE = FINAL / "01_provenance"
ANALYSIS_MODULE_PATH = FINAL / "scripts" / "analyze_partial_rerun.py"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_manifest(paths):
    manifest_path = FINAL / "MANIFEST.csv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    known = {row["path"] for row in rows}
    additions = []
    for path in paths:
        relative = path.relative_to(FINAL).as_posix()
        if relative in known:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Cannot manifest missing file: {path}")
        additions.append({
            "task": "audit_refinement",
            "path": relative,
            "description": path.name,
            "produced_by_script": "scripts/refine_partial_audits.py",
            "created_at": datetime.fromtimestamp(path.stat().st_ctime, timezone.utc).isoformat(),
        })
    with manifest_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["task", "path", "description", "produced_by_script", "created_at"],
        )
        writer.writerows(additions)


def main():
    outputs = [
        CODEGEN / "clean_hparam_check_refined.csv",
        CODEGEN / "clean_hparam_system_totals.csv",
        CODEGEN / "clean_harness_differences.csv",
        PROVENANCE / "report.md",
    ]
    for output in outputs:
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    spec = importlib.util.spec_from_file_location("partial_rerun_analysis", ANALYSIS_MODULE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("Could not load the saved AST analysis helper.")
    analysis = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = analysis
    spec.loader.exec_module(analysis)
    analysis.ALIASES["layers"] = analysis.ALIASES["layers"] + ("N",)

    projects = read_csv(ROOT / "results" / "pipeline_results_orig.csv")
    hparam_rows = []
    for row in projects:
        paper = row["paper"]
        run = str(row["run"])
        system = row["system"]
        system_dir = {
            "SENTRA-AI": "sentra",
            "Single-prompt": "single_prompt",
            "RAG-only": "rag_only",
        }[system]
        project_dir = ROOT / "pipeline_runs_orig" / paper / f"run{run}" / system_dir
        files = analysis.read_python_project(project_dir) if project_dir.is_dir() else {}
        values = analysis.collect_hparam_candidates(files, paper)
        for hyperparameter, expected in analysis.EXPECTED[paper].items():
            actual, source = values[hyperparameter]
            hparam_rows.append({
                "paper_id": paper,
                "run": run,
                "system": system,
                "hyperparameter": hyperparameter,
                "extracted_value": "" if actual is None else actual,
                "paper_value": expected,
                "matched": str(analysis.equal_numeric(actual, expected)).lower(),
                "extraction_source": source,
            })

    totals = defaultdict(lambda: {"matched": 0, "checked": 0})
    for row in hparam_rows:
        totals[row["system"]]["checked"] += 1
        totals[row["system"]]["matched"] += row["matched"] == "true"
    total_rows = [
        {
            "system": system,
            "matched": counts["matched"],
            "checked": counts["checked"],
            "matched_of_checked": f'{counts["matched"]}/{counts["checked"]}',
        }
        for system, counts in sorted(totals.items())
    ]

    test_rows = read_csv(CODEGEN / "clean_tests.csv")
    by_project = defaultdict(lambda: {"current": 0, "current_total": 0, "backup": 0, "backup_total": 0})
    for row in test_rows:
        if row["condition"] == "phase_b_saved_result" and row["harness"] == "current":
            key = (row["paper_id"], row["run"], row["system"])
            by_project[key]["current"] += int(row["passed"])
            by_project[key]["current_total"] += 1
        elif row["condition"] == "same_project" and row["harness"] == "backup":
            key = (row["paper_id"], row["run"], row["system"])
            by_project[key]["backup"] += int(row["passed"])
            by_project[key]["backup_total"] += row["test_id"] != "SUITE_ERROR"
    difference_rows = []
    for key, scores in sorted(by_project.items()):
        if scores["current"] != scores["backup"]:
            difference_rows.append({
                "paper_id": key[0],
                "run": key[1],
                "system": key[2],
                "current_passed": scores["current"],
                "current_total": scores["current_total"],
                "backup_passed": scores["backup"],
                "backup_total": scores["backup_total"],
                "changed": "true",
            })

    write_csv(
        outputs[0],
        ["paper_id", "run", "system", "hyperparameter", "extracted_value", "paper_value", "matched", "extraction_source"],
        hparam_rows,
    )
    write_csv(outputs[1], ["system", "matched", "checked", "matched_of_checked"], total_rows)
    write_csv(
        outputs[2],
        [
            "paper_id", "run", "system", "current_passed", "current_total",
            "backup_passed", "backup_total", "changed",
        ],
        difference_rows,
    )

    refined_match_count = sum(row["matched"] == "true" for row in hparam_rows)
    refined_check_count = len(hparam_rows)
    difference_details = "; ".join(
        f'{row["paper_id"]}/run{row["run"]}/{row["system"]}: '
        f'{row["current_passed"]}/{row["current_total"]} vs '
        f'{row["backup_passed"]}/{row["backup_total"]}'
        for row in difference_rows
    )
    provenance_report = f"""# Provenance and audit refinement

The interrupted Phase B artifacts remain in their original locations and were not copied, moved, or overwritten. This continuation used them read-only. No Git operation or LLM call was made.

The first AST summary omitted the Transformer constructor's uppercase `N` alias for layer count. The refined extraction in `02_codegen/clean_hparam_check_refined.csv` includes that alias and supersedes the earlier AST tally of 18/30 in `02_codegen/clean_hparam_check.csv`: the refined tally is {refined_match_count}/{refined_check_count}. Per-system totals are in `02_codegen/clean_hparam_system_totals.csv`.

The same-project harness differences are listed in `02_codegen/clean_harness_differences.csv`: {difference_details}.

The initial local-only analysis attempt failed with `ModuleNotFoundError: No module named 'app'` before producing any outputs. The import path was corrected, and the completed analysis and manifest verification are recorded in the code-generation task output. No files outside `results_final/` were intentionally created or modified by this refinement.
"""
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    outputs[3].write_text(provenance_report, encoding="utf-8")
    append_manifest([Path(__file__).resolve(), *outputs])

    with (FINAL / "MANIFEST.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest_paths = {row["path"] for row in manifest_rows}
    tracked_files = {
        path.relative_to(FINAL).as_posix()
        for path in FINAL.rglob("*")
        if path.is_file()
    }
    unlisted = sorted(tracked_files - manifest_paths)
    nonexistent = sorted(
        row["path"] for row in manifest_rows
        if not (FINAL / Path(row["path"])).is_file()
    )
    if unlisted or nonexistent:
        raise RuntimeError(f"Manifest check failed: unlisted={unlisted}; nonexistent={nonexistent}")
    print(f"refined_hparams={refined_match_count}/{refined_check_count}")
    print(f"harness_differences={len(difference_rows)}")
    print(f"manifest_entries={len(manifest_rows)}")
    print("manifest_verification=passed")


if __name__ == "__main__":
    main()
