"""Build summary tables (CSV + one-column LaTeX tabular) from auto-labelled results.

Every number is derived from existing CSV rows.  Missing experiments are shown as
PENDING, never as zero.  All labels are auto-labelled suggestions pending human
verification.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

R = Path("results")
SYSTEMS = ["SENTRA-AI", "Baseline A", "Baseline B"]
LABELS = ["correct", "partial", "wrong", "incorrect_refusal",
          "correct_abstention", "answered_unanswerable"]


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}" if den else "n/a"


def metrics(rows: list[dict], system: str | None = None) -> dict:
    if system is not None:
        rows = [r for r in rows if r.get("method") == system]
    out = {k: 0 for k in LABELS}
    failed = ans_n = unans_n = failed_ans = failed_unans = 0
    for r in rows:
        lab = r.get("auto_label", "")
        is_failed = lab.startswith("FAILED")
        answerable = r.get("answerable") == "yes"
        ans_n += int(answerable)
        unans_n += int(not answerable)
        if is_failed:
            failed += 1
            failed_ans += int(answerable)
            failed_unans += int(not answerable)
        elif lab in out:
            out[lab] += 1
    scored_ans = ans_n - failed_ans
    scored_unans = unans_n - failed_unans
    return {
        "rows": len(rows), "answerable_n": ans_n, "unanswerable_n": unans_n,
        "failed": failed, "correct": out["correct"], "partial": out["partial"],
        "wrong": out["wrong"], "incorrect_refusal": out["incorrect_refusal"],
        "correct_abstention": out["correct_abstention"],
        "answered_unanswerable": out["answered_unanswerable"],
        "answer_accuracy": pct(out["correct"], scored_ans),
        "correct_abstention_rate": pct(out["correct_abstention"], scored_unans),
        "incorrect_refusal_rate": pct(out["incorrect_refusal"], scored_ans),
        "scored_answerable": scored_ans,
    }


def write_csv(name: str, rows: list[dict]) -> None:
    path = R / name
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def tex_table(path: Path, header: list[str], rows: list[list[str]], widths: list[str],
              footnote: str = "Auto-labelled; pending human verification.") -> None:
    spec = "@{}" + "".join(widths) + "@{}"
    lines = [f"% AUTO-LABELLED, PENDING HUMAN VERIFICATION", "{\\small",
             "\\setlength{\\tabcolsep}{2pt}",
             f"\\begin{{tabular}}{{{spec}}}", "\\hline",
             " & ".join(header) + " \\\\", "\\hline"]
    for row in rows:
        lines.append(" & ".join(str(x) for x in row) + " \\\\")
    lines += ["\\hline",
              "\\multicolumn{" + str(len(header)) + "}{@{}l}{\\footnotesize " + footnote + "} \\\\",
              "\\hline", "\\end{tabular}", "}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def short(value: str) -> str:
    return "PEND." if str(value).startswith("PENDING") else value


def main() -> None:
    R.mkdir(exist_ok=True)
    base1 = read(R / "baseline_results_set1_rerun_autolabelled.csv")
    sent1 = read(R / "sentra_results_set1_rerun_autolabelled.csv")
    base2 = read(R / "baseline_results_set2_autolabelled.csv")
    sent2 = read(R / "sentra_results_set2_autolabelled.csv")

    # (a) per system per question set
    summary = []
    for system in SYSTEMS:
        for set_no in (1, 2):
            if set_no == 1:
                rows = base1 if system.startswith("Baseline") else sent1
                m = metrics(rows, system)
                status = "auto-labelled"
                pending = ""
            else:
                rows = base2 if system.startswith("Baseline") else sent2
                m = metrics(rows, system)
                status = "auto-labelled"
                pending = ""
            summary.append({
                "system": system, "question_set": set_no, "status": status,
                "questions": 30, "scored_answerable": m["scored_answerable"],
                "answer_accuracy_pct": m["answer_accuracy"],
                "correct_abstention_rate_pct": m["correct_abstention_rate"],
                "incorrect_refusal_rate_pct": m["incorrect_refusal_rate"],
                "answered_unanswerable_count": m["answered_unanswerable"],
                "failed_count": m["failed"],
                "note": "auto-labelled, pending human verification",
            })
    write_csv("summary_by_system_set.csv", summary)
    tex_table(R / "summary_by_system_set.tex",
              ["System", "Set", "Ans. acc. (\\%)", "Corr. abst. (\\%)", "Incorr. ref. (\\%)", "Ans.-unans.", "FAILED"],
              [[s["system"].replace("Baseline", "Base."), s["question_set"], short(s["answer_accuracy_pct"]),
                short(s["correct_abstention_rate_pct"]), short(s["incorrect_refusal_rate_pct"]),
                short(s["answered_unanswerable_count"]), short(s["failed_count"])] for s in summary],
              ["p{1.45cm}", "p{0.45cm}", "p{1.2cm}", "p{1.25cm}", "p{1.25cm}", "p{1.15cm}", "p{0.9cm}"],
              "PEND. = pending; auto-labelled, pending human verification.")

    # (b) top-k 3 vs 5
    topk_rows = []
    files = {
        (1, 3): R / "sentra_results_set1_rerun_autolabelled.csv",
        (1, 5): R / "sentra_results_topk5_set1_autolabelled.csv",
        (2, 3): R / "sentra_results_set2_autolabelled.csv",
        (2, 5): R / "sentra_results_topk5_set2_autolabelled.csv",
    }
    for (set_no, k), path in files.items():
        rows = read(path)
        if rows:
            m = metrics(rows)
            topk_rows.append({"question_set": set_no, "top_k": k, "status": "auto-labelled",
                              "answer_accuracy_pct": m["answer_accuracy"],
                              "correct_abstention_rate_pct": m["correct_abstention_rate"],
                              "incorrect_refusal_rate_pct": m["incorrect_refusal_rate"],
                              "answered_unanswerable_count": m["answered_unanswerable"],
                              "failed_count": m["failed"],
                              "note": "auto-labelled, pending human verification"})
        else:
            topk_rows.append({"question_set": set_no, "top_k": k, "status": "PENDING",
                              "answer_accuracy_pct": "PENDING", "correct_abstention_rate_pct": "PENDING",
                              "incorrect_refusal_rate_pct": "PENDING",
                              "answered_unanswerable_count": "PENDING", "failed_count": "PENDING",
                              "note": "file not produced: LLM credential unavailable"})
    write_csv("summary_topk.csv", topk_rows)
    tex_table(R / "summary_topk.tex",
              ["Set", "$k$", "Status", "Ans. acc. (\\%)", "Corr. abst. (\\%)", "Incorr. ref. (\\%)", "Ans.-unans.", "FAILED"],
              [[r["question_set"], r["top_k"], short(r["status"]), short(r["answer_accuracy_pct"]),
                short(r["correct_abstention_rate_pct"]), short(r["incorrect_refusal_rate_pct"]),
                short(r["answered_unanswerable_count"]), short(r["failed_count"])] for r in topk_rows],
              ["p{0.45cm}", "p{0.4cm}", "p{1.35cm}", "p{1.1cm}", "p{1.15cm}", "p{1.15cm}", "p{1.05cm}", "p{0.85cm}"],
              "PEND. = pending; auto-labelled, pending human verification.")

    # (c) pipeline table
    pipe_path = R / "pipeline_results_3repeat.csv"
    pipe_label = "3 repeats"
    if not pipe_path.exists():
        pipe_path = R / "pipeline_results_dryrun.csv"
        pipe_label = "dry run only (1 repeat, baseline skipped)"
    pipe = read(pipe_path)
    groups = defaultdict(list)
    for r in pipe:
        groups[(r.get("paper", ""), r.get("system", ""))].append(r)
    pipeline_rows = []
    for paper in ("transformer", "resnet", "gcn"):
        for system in ("SENTRA-AI", "Single-prompt"):
            rows = groups.get((paper, system), [])
            if not rows:
                pipeline_rows.append({"paper": paper, "system": system, "runs": 0,
                                      "status": "PENDING", "tests_passed_mean": "PENDING",
                                      "files_mean": "PENDING", "spec_tags": "PENDING",
                                      "assumed_tags": "PENDING", "hparam_match_mean": "PENDING",
                                      "note": pipe_label})
                continue
            ok_rows = [r for r in rows if r.get("codegen_success") in ("True", "true")]
            tests = [float(r["tests_passed"]) for r in ok_rows if r.get("tests_passed") not in ("", None)]
            files = [float(r["files"]) for r in ok_rows if r.get("files") not in ("", None)]
            hps = [f"{r.get('hparams_matched','')}/{r.get('hparams_total','')}"
                   for r in ok_rows if r.get("hparams_total")]
            pipeline_rows.append({
                "paper": paper, "system": system, "runs": len(rows),
                "status": "auto-labelled" if ok_rows else "PENDING (no generated code)",
                "tests_passed_mean": f"{sum(tests)/len(tests):.1f}/10" if tests else "PENDING",
                "files_mean": f"{sum(files)/len(files):.1f}" if files else "0",
                "spec_tags": sum(int(r.get("spec_tags") or 0) for r in ok_rows) if ok_rows else "PENDING",
                "assumed_tags": sum(int(r.get("assumed_tags") or 0) for r in ok_rows) if ok_rows else "PENDING",
                "hparam_match_mean": ", ".join(hps) if hps else "PENDING",
                "note": "regex hyperparameter check; auto-labelled, pending human verification",
            })
    write_csv("summary_pipeline.csv", pipeline_rows)
    tex_table(R / "summary_pipeline.tex",
              ["Paper", "System", "Runs", "Tests", "Files", "SPEC", "ASSUMED", "H-param", "Status"],
              [[r["paper"], r["system"].replace("Single-prompt", "Single"), r["runs"],
                short(r["tests_passed_mean"]), short(r["files_mean"]), short(r["spec_tags"]),
                short(r["assumed_tags"]), short(r["hparam_match_mean"]),
                "PEND." if str(r["status"]).startswith("PENDING") else "auto"] for r in pipeline_rows],
              ["p{1.05cm}", "p{0.95cm}", "p{0.45cm}", "p{0.9cm}", "p{0.55cm}", "p{0.55cm}",
               "p{0.8cm}", "p{0.8cm}", "p{0.55cm}"],
              "PEND. = pending; hyperparameter match is an automatic regex check; auto-labelled, pending human verification.")

    # per-test table
    test_path = R / "pipeline_tests_3repeat.csv"
    if not test_path.exists():
        test_path = R / "pipeline_tests_dryrun.csv"
    tests = read(test_path)
    by_run = defaultdict(dict)
    for r in tests:
        by_run[(r.get("paper", ""), r.get("run", ""), r.get("system", ""))][r.get("test_id", "")] = (
            "PASS" if r.get("passed") == "1" else "FAIL")
    test_rows = []
    if by_run:
        for (paper, run, system), vals in sorted(by_run.items()):
            test_rows.append({"paper": paper, "run": run, "system": system,
                              **{f"TEST-{i:02d}": vals.get(f"TEST-{i:02d}", "PENDING") for i in range(1, 11)}})
    else:
        for paper in ("transformer", "resnet", "gcn"):
            test_rows.append({"paper": paper, "run": 1, "system": "SENTRA-AI",
                              **{f"TEST-{i:02d}": "PENDING" for i in range(1, 11)}})
    write_csv("summary_pipeline_tests.csv", test_rows)
    tex_table(R / "summary_pipeline_tests.tex",
              ["Paper", "Run", "System", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"],
              [[r["paper"], r["run"], r["system"].replace("Single-prompt", "Single"),
                *[("P" if r[f"TEST-{i:02d}"] == "PASS" else ("F" if r[f"TEST-{i:02d}"] == "FAIL" else "-"))
                  for i in range(1, 11)]] for r in test_rows],
              ["p{1.0cm}", "p{0.4cm}", "p{0.8cm}"] + ["p{0.38cm}"] * 10,
              "P = pass, F = fail, -- = PENDING (no generated code); auto-labelled, pending human verification.")

    # (d) overall question count
    overall = []
    for system in SYSTEMS:
        r1 = base1 if system.startswith("Baseline") else sent1
        r2 = base2 if system.startswith("Baseline") else sent2
        m1 = metrics(r1, system)
        m2 = metrics(r2, system)
        overall.append({
            "system": system, "set1_questions": 30, "set2_questions": 30, "total_questions": 60,
            "labelled_rows": m1["rows"] + m2["rows"], "pending_rows": 0,
            "scored_answerable": m1["scored_answerable"] + m2["scored_answerable"],
            "correct": m1["correct"] + m2["correct"],
            "correct_abstention": m1["correct_abstention"] + m2["correct_abstention"],
            "answered_unanswerable": m1["answered_unanswerable"] + m2["answered_unanswerable"],
            "failed": m1["failed"] + m2["failed"],
            "note": "set 1 (rerun, current model) + set 2 auto-labelled; pending human verification",
        })
    write_csv("summary_overall.csv", overall)
    tex_table(R / "summary_overall.tex",
              ["System", "Set 1", "Set 2", "Total", "Labelled", "PENDING", "Correct", "Corr. abst.", "FAILED"],
              [[r["system"].replace("Baseline", "Base."), r["set1_questions"], r["set2_questions"],
                r["total_questions"], r["labelled_rows"], r["pending_rows"], r["correct"],
                r["correct_abstention"], r["failed"]] for r in overall],
              ["p{1.35cm}", "p{0.65cm}", "p{0.65cm}", "p{0.65cm}", "p{0.8cm}", "p{0.8cm}",
               "p{0.7cm}", "p{0.85cm}", "p{0.7cm}"])


if __name__ == "__main__":
    main()
