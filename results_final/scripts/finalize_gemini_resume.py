import csv
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results_final"
LOG_PATH = FINAL / "logs" / "llm_calls.jsonl"
MANIFEST_PATH = FINAL / "MANIFEST.csv"
PARTIAL_RESULTS = ROOT / "results" / "pipeline_results_orig.csv"
NEW_RESULTS = FINAL / "02_codegen" / "pipeline_results_resume_gemini.csv"
NEW_TESTS = FINAL / "02_codegen" / "pipeline_tests_resume_gemini.csv"
STATUS_PATH = FINAL / "02_codegen" / "phase_b_gemini_status.csv"
PARTIAL_TARGET = (
    FINAL / "02_codegen" / "projects" / "transformer" / "run3" / "sentra"
)


def read_events():
    with LOG_PATH.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_aborted_event(events):
    started = {
        event["request_id"]: event
        for event in events
        if event.get("event") == "request_started"
    }
    ended = {
        event["request_id"]
        for event in events
        if event.get("event") in {"request_completed", "request_failed", "request_aborted"}
    }
    inflight = sorted(set(started) - ended)
    if not inflight:
        return events
    request_id = inflight[-1]
    request = started[request_id]
    attempts = [
        event for event in events
        if event.get("event") == "http_attempt" and event.get("request_id") == request_id
    ]
    error = (
        "Gemini returned HTTP 429 quota exceeded. The runner was stopped during the provider "
        "adapter retry delay; no further project slots were launched."
    )
    event = {
        "event": "request_aborted",
        "request_id": request_id,
        "model": request["model"],
        "temperature": request["temperature"],
        "prompt_sha256": request["prompt_sha256"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "http_attempts_before_stop": len(attempts),
        "error": error,
    }
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=True) + "\n")
    events.append(event)
    return events


def append_manifest():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest is missing: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    known = {row["path"] for row in rows}
    additions = []
    for path in sorted(FINAL.rglob("*")):
        if not path.is_file() or path == MANIFEST_PATH:
            continue
        relative = path.relative_to(FINAL).as_posix()
        if relative in known:
            continue
        additions.append({
            "task": "phase_b_resume",
            "path": relative,
            "description": "Gemini continuation audit artifact",
            "produced_by_script": "scripts/finalize_gemini_resume.py",
            "created_at": datetime.fromtimestamp(path.stat().st_ctime, timezone.utc).isoformat(),
        })
    if additions:
        with MANIFEST_PATH.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["task", "path", "description", "produced_by_script", "created_at"],
            )
            writer.writerows(additions)


def main():
    for path in (LOG_PATH, PARTIAL_RESULTS, NEW_RESULTS, NEW_TESTS):
        if not path.is_file():
            raise FileNotFoundError(f"Required audit input is missing: {path}")
    if STATUS_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing status file: {STATUS_PATH}")

    events = append_aborted_event(read_events())
    starts = [event for event in events if event.get("event") == "request_started"]
    completed = [event for event in events if event.get("event") == "request_completed"]
    failures = [
        event for event in events
        if event.get("event") in {"request_failed", "request_aborted"}
    ]
    http_attempts = [event for event in events if event.get("event") == "http_attempt"]
    with PARTIAL_RESULTS.open("r", encoding="utf-8-sig", newline="") as stream:
        old_rows = list(csv.DictReader(stream))
    existing_slots = {
        (row["paper"], int(row["run"]), row["system"])
        for row in old_rows
    }
    intended_slots = {
        (paper, run, system)
        for paper in ("transformer", "resnet", "gcn")
        for run in range(1, 4)
        for system in ("SENTRA-AI", "Single-prompt", "RAG-only")
    }
    still_missing = intended_slots - existing_slots
    with NEW_RESULTS.open("r", encoding="utf-8-sig", newline="") as stream:
        new_rows = list(csv.DictReader(stream))
    with NEW_TESTS.open("r", encoding="utf-8-sig", newline="") as stream:
        new_tests = list(csv.DictReader(stream))
    http_by_request = {}
    for event in http_attempts:
        http_by_request[event["request_id"]] = http_by_request.get(event["request_id"], 0) + 1
    partial_files = [path for path in PARTIAL_TARGET.rglob("*") if path.is_file()]
    model = starts[0]["model"] if starts else ""
    temperature = starts[0]["temperature"] if starts else ""
    aborted = failures[-1] if failures else {}

    status_rows = [
        ("provider_model", model, "configured Gemini model"),
        ("temperature", temperature, "from provider configuration"),
        ("request_started_count", len(starts), "computed from llm_calls.jsonl"),
        ("request_completed_count", len(completed), "computed from llm_calls.jsonl"),
        ("request_aborted_count", len(failures), "includes the quota-blocked in-flight request"),
        ("http_attempt_count", len(http_attempts), "computed from llm_calls.jsonl"),
        ("quota_blocked_request_attempts", http_by_request.get(aborted.get("request_id"), 0), "HTTP attempts before stop"),
        ("new_result_rows", len(new_rows), "computed from pipeline_results_resume_gemini.csv"),
        ("new_test_rows", len(new_tests), "computed from pipeline_tests_resume_gemini.csv"),
        ("unfilled_slots", len(still_missing), "original three-paper matrix minus saved result rows"),
        ("partial_transformer_run3_sentra_files", len(partial_files), "metadata-only project; do not overwrite"),
        ("failure", aborted.get("error", "No in-flight request failure recorded"), "provider error"),
    ]
    with STATUS_PATH.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value", "basis"])
        writer.writerows(status_rows)

    append_manifest()
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    tracked = {
        path.relative_to(FINAL).as_posix()
        for path in FINAL.rglob("*")
        if path.is_file()
    }
    listed = {row["path"] for row in manifest}
    missing_files = [row["path"] for row in manifest if not (FINAL / row["path"]).is_file()]
    if tracked - listed or missing_files:
        raise RuntimeError(f"Manifest mismatch: unlisted={sorted(tracked-listed)}, missing={missing_files}")
    print(f"requests_started={len(starts)} completed={len(completed)} aborted={len(failures)}")
    print(f"http_attempts={len(http_attempts)} result_rows={len(new_rows)} test_rows={len(new_tests)}")
    print(f"unfilled_slots={len(still_missing)} partial_project_files={len(partial_files)}")
    print(f"manifest_entries={len(manifest)} manifest_verification=passed")


if __name__ == "__main__":
    main()
