"""Assemble Phase 6 evidence from local deterministic tests and saved outputs."""
from __future__ import annotations

import csv
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "results" / "agent_evaluation_evidence"
OUTPUT = ROOT / "results" / "agent_evaluation.csv"
SUMMARY = ROOT / "results" / "agent_evaluation_summary.md"
CHART_DIR = ROOT / "results" / "agent_evaluation_charts"

RESPONSIBILITIES = {
    "Domain Gateway": "Classify document/task relevance and reject unsupported domains or requests.",
    "Research Agent": "Retrieve session-local evidence, answer from it, preserve source/page provenance, abstain on unsupported queries.",
    "Coding Agent": "Generate modular code only when guardrail permits, trace specifications, and surface generation failures.",
    "ML Testing Agent": "Run ten local structural/numerical checks on generated projects.",
}

TEST_INFO = {
    "TEST-01": ("positive/failure", "Valid AST passes; malformed syntax is reported."),
    "TEST-02": ("positive/failure", "A target ML module/class is discovered; syntax-blocked cases fail/skip."),
    "TEST-03": ("positive/failure", "A discovered model instantiates; invalid constructors fail/skip."),
    "TEST-04": ("positive/negative/failure", "Forward pass runs; invalid input/signature fails explicitly."),
    "TEST-05": ("positive/failure", "Forward output has valid tensor shape; absent output is skipped/fails."),
    "TEST-06": ("positive/failure", "No NaN/Inf in output/parameters; absent output is skipped/fails."),
    "TEST-07": ("positive/negative/failure", "Variable batch inputs run; unsupported shapes fail."),
    "TEST-08": ("positive/failure", "Backward pass has gradient flow; absent output is skipped/fails."),
    "TEST-09": ("positive/failure", "Optimizer step updates parameters; invalid/no-trainable cases fail."),
    "TEST-10": ("positive/negative/failure", "Evaluation/edge inputs complete; incompatible input fails/skips."),
}


def read_junit(path: Path) -> list[dict[str, str]]:
    root = ET.parse(path).getroot()
    rows = []
    for tc in root.findall(".//testcase"):
        fail = tc.find("failure") is not None or tc.find("error") is not None
        rows.append({
            "name": tc.attrib.get("name", ""),
            "passed": str(int(not fail)),
        })
    return rows


def row(agent, case_id, category, expected, observed, passed, metric, value, denominator,
        source, caveat):
    return {
        "agent": agent,
        "intended_responsibility": RESPONSIBILITIES[agent],
        "case_id": case_id,
        "case_type": category,
        "expected_outcome": expected,
        "observed_outcome": observed,
        "passed": str(int(passed)),
        "metric": metric,
        "metric_value": value,
        "metric_denominator": denominator,
        "evidence_source": source,
        "caveat": caveat,
    }


def build_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    domain_path = EVIDENCE / "domain_gateway_cases.csv"
    for rec in csv.DictReader(domain_path.open(encoding="utf-8-sig", newline="")):
        rows.append(row(
            "Domain Gateway", rec["case_id"], rec["category"], rec["expected"], rec["observed"],
            int(rec["passed"]), "scenario_pass", rec["passed"], "1",
            "agent_evaluation_evidence/domain_gateway_cases.csv",
            "Stubbed downstream ResearchAgent; deterministic component behavior, not end-to-end paper classification.",
        ))

    research_tests = read_junit(EVIDENCE / "research_agent_junit.xml")
    for i, rec in enumerate(research_tests, 1):
        category = "failure" if "failure" in rec["name"] else (
            "negative" if any(k in rec["name"] for k in ("refuses", "validates_empty", "hallucinating")) else "positive"
        )
        rows.append(row(
            "Research Agent", f"RA-UT-{i:02d}", category,
            "Existing deterministic unit test assertion passes.",
            f"{rec['name']}: {'PASS' if rec['passed']=='1' else 'FAIL'}",
            int(rec["passed"]), "unit_test_pass", rec["passed"], "1",
            "agent_evaluation_evidence/research_agent_junit.xml",
            "Tests use synthetic PDFs/embeddings and mocked LLM calls; no production API evaluation.",
        ))

    code_tests = read_junit(EVIDENCE / "code_agent_junit.xml")
    for i, rec in enumerate(code_tests, 1):
        category = "negative" if any(k in rec["name"] for k in ("truncated", "syntax", "graph_attention")) else "positive"
        rows.append(row(
            "Coding Agent", f"CA-UT-{i:02d}", category,
            "Existing deterministic unit test assertion passes.",
            f"{rec['name']}: {'PASS' if rec['passed']=='1' else 'FAIL'}",
            int(rec["passed"]), "unit_test_pass", rec["passed"], "1",
            "agent_evaluation_evidence/code_agent_junit.xml",
            "Generation uses mocked responses; no production API evaluation.",
        ))
    for rec in csv.DictReader((EVIDENCE / "code_agent_failure_cases.csv").open(encoding="utf-8-sig", newline="")):
        rows.append(row(
            "Coding Agent", rec["case_id"], rec["category"], rec["expected"], rec["observed"],
            int(rec["passed"]), "deterministic_scenario_pass", rec["passed"], "1",
            "agent_evaluation_evidence/code_agent_failure_cases.csv",
            rec["evidence_note"],
        ))

    test_names = {f"TEST-{i:02d}": "" for i in range(1, 11)}
    for rec in csv.DictReader((ROOT / "results" / "pipeline_tests_retested.csv").open(encoding="utf-8-sig", newline="")):
        test_id = rec["test_id"]
        category, expected = TEST_INFO.get(test_id, ("failure", "A test result is recorded."))
        passed = int(rec["passed"])
        rows.append(row(
            "ML Testing Agent", f"{rec['paper']}-{rec['run']}-{rec['system']}-{test_id}",
            category, expected,
            f"{rec['paper']}/{rec['run']}/{rec['system']}: {'PASS' if passed else 'FAIL/SKIP'}"
            + (f" — {rec['error'].splitlines()[0][:240]}" if rec["error"] else ""),
            passed, "saved_project_test_pass", str(passed), "1",
            "pipeline_tests_retested.csv",
            "Reuses Phase 5 results; the synthetic test suite has known model-input compatibility failures; no code regeneration.",
        ))

    return rows


def load_font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def draw_bars(path: Path, title: str, values: list[tuple[str, int, int]], subtitle: str):
    width, height = 1900, 1050
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((100, 45), title, fill="#17283f", font=load_font(44, True))
    draw.text((100, 110), subtitle, fill="#444444", font=load_font(26))
    left, top, bottom, right = 300, 235, 850, 1770
    draw.line((left, top, left, bottom), fill="#26364a", width=4)
    draw.line((left, bottom, right, bottom), fill="#26364a", width=4)
    max_value = max((passed / total for _, passed, total in values), default=1)
    max_value = max(1.0, max_value)
    for tick in range(0, 101, 20):
        y = bottom - (bottom - top) * tick / 100
        draw.line((left - 10, int(y), right, int(y)), fill="#e1e6eb", width=2)
        draw.text((210, int(y) - 16), f"{tick}%", fill="#333333", font=load_font(23))
    slot = (right - left) / len(values)
    bar_half_width = min(120, slot * 0.32)
    for i, (label, passed, total) in enumerate(values):
        pct = passed / total * 100 if total else 0
        xmid = left + slot * (i + 0.5)
        y = bottom - (bottom - top) * pct / 100
        color = ["#4c78a8", "#72a0c1", "#59a14f", "#e15759"][i % 4]
        draw.rectangle((int(xmid - bar_half_width), int(y), int(xmid + bar_half_width), bottom), fill=color)
        draw.text((int(xmid - 75), int(y) - 42), f"{passed}/{total}", fill="#17283f", font=load_font(28, True))
        lines = label.split("\n")
        for j, line in enumerate(lines):
            box = draw.textbbox((0, 0), line, font=load_font(23))
            draw.text((int(xmid - (box[2] - box[0]) / 2), bottom + 20 + j * 30), line, fill="#222222", font=load_font(23))
    image.save(path, dpi=(300, 300))


def main() -> None:
    if OUTPUT.exists() or SUMMARY.exists() or CHART_DIR.exists():
        raise FileExistsError("Refusing to overwrite an existing Phase 6 output.")
    CHART_DIR.mkdir(parents=True)
    rows = build_rows()
    fields = list(rows[0])
    with OUTPUT.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for r in rows:
        grouped.setdefault(r["agent"], [0, 0])
        grouped[r["agent"]][0] += int(r["passed"])
        grouped[r["agent"]][1] += 1

    # This combines deliberately different evidence types only for compact
    # visualization; labels retain denominators and the report explains limits.
    draw_bars(
        CHART_DIR / "component_case_pass_rates.png",
        "Component evaluation outcomes",
        [(name, *grouped[name]) for name in RESPONSIBILITIES],
        "Pass rates use each agent's own evidence source and denominator; not a cross-agent benchmark.",
    )
    ml_by_test = {}
    for r in rows:
        if r["agent"] == "ML Testing Agent":
            parts = r["case_id"].rsplit("-", 2)
            tid = f"{parts[-2]}-{parts[-1]}"
            ml_by_test.setdefault(tid, [0, 0])
            ml_by_test[tid][0] += int(r["passed"])
            ml_by_test[tid][1] += 1
    draw_bars(
        CHART_DIR / "ml_test_tier_pass_counts.png",
        "Saved-project test outcomes by tier",
        [(tid.replace("TEST-", "T") + "\npass/27", *ml_by_test[tid]) for tid in sorted(ml_by_test)],
        "Reuses Phase 5 retest CSV; each bar is passed projects / 27 saved projects.",
    )

    lines = [
        "# Systematic evaluation of the four agent components",
        "",
        "## Scope and evidence",
        "",
        "This evaluation uses the repository's existing unit tests, deterministic injected failure cases, and saved Phase 5 project tests. It does not regenerate code or make LLM/API calls. Domain Gateway cases use a stubbed ResearchAgent; this tests gateway decision branches, not end-to-end classification. Phase 1 `guardrail_stress.csv` is related EvidenceGuardrail evidence and is not counted as Domain Gateway performance.",
        "",
        "| Agent | Intended responsibility | Evidence | Cases / denominator | Observed |",
        "|---|---|---|---:|---:|",
    ]
    details = {
        "Domain Gateway": "Four deterministic stub cases: positive ML+supported task, unsupported document, relevant document/unsupported task, and downstream exception propagation.",
        "Research Agent": "Existing unit tests cover provenance, multi-document retrieval, abstention, session isolation, invalid input/session, faithful/partial/hallucinated mock outputs, and LLM fallback.",
        "Coding Agent": "Existing unit tests cover family detection, manifests, truncation, generation, syntax repair, and import healing; two injected negative/failure cases test guardrail blocking and LLM outage.",
        "ML Testing Agent": "All 27 saved generated projects and their 10 test tiers are reused from Phase 5; no retest was rerun for this phase.",
    }
    for name in RESPONSIBILITIES:
        passed, total = grouped[name]
        lines.append(f"| {name} | {RESPONSIBILITIES[name]} | See `agent_evaluation.csv` and evidence directory | {passed}/{total} rows passed | {details[name]} |")
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        f"- The CSV contains {len(rows)} row-level cases. Domain Gateway: 4/4 deterministic stub scenarios; Research Agent: 12/12 existing unit tests; Coding Agent: 13/13 existing/injected checks; ML Testing Agent: 85/270 saved project test rows.",
        "- These denominators are not comparable: three are component-level deterministic test cases and one is a count of individual model test outcomes across generated projects.",
        "- The 270 ML-testing outcomes are not 270 independent models: they are 27 saved projects × 10 tiers. Several tier failures are downstream skips following incompatible model input shapes/signatures.",
        "- The Phase 5 Transformer/SENTRA-AI run 1 discrepancy was investigated. Its historical row is 10/10, but both the preserved pre-edit harness and current harness return 3/10 on the saved project. This discrepancy is unresolved; historical run score is not treated as a valid comparator. See `agent_evaluation_evidence/transformer_sentra_run1_harness_diagnostic.csv`.",
        "- The existing Phase 5 test outcomes show ResNet unchanged, Transformer/SENTRA-AI run 1 not unchanged, and GCN/SENTRA-AI run 2 gaining seven passes. These are execution test outcomes, not proof of implementation correctness.",
        "- Unit tests do not establish production accuracy, external-validity, or performance against human annotations. Human annotation remains pending.",
    ]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"rows={len(rows)}")
    for name, (passed, total) in grouped.items():
        print(f"{name}: {passed}/{total}")


if __name__ == "__main__":
    main()
