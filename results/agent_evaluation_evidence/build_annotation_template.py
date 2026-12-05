"""Build blinded, empty two-annotator sheets; never populate annotations."""
from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "manual_review.csv"
OUTPUT = ROOT / "results" / "annotation_sheet.csv"
OUT_A = ROOT / "results" / "annotation_sheet_annotator1.csv"
OUT_B = ROOT / "results" / "annotation_sheet_annotator2.csv"
REPORT = ROOT / "results" / "annotator_agreement_report.md"
PAPER_PATHS = {
    "transformer": "Attention.pdf",
    "resnet": "ML.pdf",
    "gcn": "semisupervised.pdf",
}

CORRECTNESS = "CORRECT|PARTIAL|INCORRECT|REFUSAL|UNSCORABLE"
EVIDENCE = "SUPPORTED|PARTIALLY_SUPPORTED|UNSUPPORTED|NO_CITATION|UNABLE_TO_VERIFY"


def load_source():
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"system", "paper", "q_no", "question", "system_answer"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Unexpected manual review schema: {list(rows[0]) if rows else 'empty'}")
    return rows


def make_catalog(rows):
    out = []
    for i, row in enumerate(rows, 1):
        paper = row["paper"]
        record_id = f"ANN-{i:04d}"
        out.append({
            "record_id": record_id,
            "paper_id": paper,
            "source_pdf": PAPER_PATHS.get(paper, ""),
            "question_id": f"{paper}-Q{row['q_no']}",
            "question": row["question"],
            "system_answer": row["system_answer"],
            "correctness_label_annotator1": "",
            "correctness_label_annotator2": "",
            "evidence_label_annotator1": "",
            "evidence_label_annotator2": "",
            "supporting_quote_annotator1": "",
            "supporting_quote_annotator2": "",
            "page_or_section_annotator1": "",
            "page_or_section_annotator2": "",
            "rationale_annotator1": "",
            "rationale_annotator2": "",
            "adjudication": "",
        })
    return out


def write_rows(path: Path, rows, fields):
    if path.exists():
        raise FileExistsError(path)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if any(p.exists() for p in (OUTPUT, OUT_A, OUT_B, REPORT)):
        raise FileExistsError("Refusing to overwrite existing annotation outputs.")
    source = load_source()
    catalog = make_catalog(source)
    fields = list(catalog[0])
    write_rows(OUTPUT, catalog, fields)

    annotator_fields = [
        "record_id", "paper_id", "source_pdf", "question_id", "question", "system_answer",
        "correctness_label", "evidence_support_label", "supporting_quote",
        "page_or_section", "rationale",
    ]
    for output, seed in ((OUT_A, 4101), (OUT_B, 9203)):
        rows = [{
            "record_id": r["record_id"],
            "paper_id": r["paper_id"],
            "source_pdf": r["source_pdf"],
            "question_id": r["question_id"],
            "question": r["question"],
            "system_answer": r["system_answer"],
            "correctness_label": "",
            "evidence_support_label": "",
            "supporting_quote": "",
            "page_or_section": "",
            "rationale": "",
        } for r in catalog]
        random.Random(seed).shuffle(rows)
        write_rows(output, rows, annotator_fields)

    report = f"""# Inter-annotator agreement

**Status: PENDING HUMAN INPUT.** No human annotations were found in the available label files.

## Input audit

- Source item pool: `{SOURCE.name}` ({len(source)} rows).
- Existing `my_label`, `human_label`, `annotator2_label`, and `annotator2_label` fields are empty in the audited CSVs.
- Auto-labels and draft gold answers were not treated as human annotations.
- Annotation rows prepared: {len(catalog)}; human labels filled by this tool: 0.

## Agreement result

| Statistic | Result |
|---|---|
| Paired human annotations | 0 |
| Raw agreement counts | Not computable |
| Percent agreement | Not computable |
| Cohen's kappa | Not computable |
| Interpretation | Pending human input |

Cohen's kappa must be computed separately for correctness and evidence-support labels after both annotators independently fill their sheets and rows are paired by `record_id`. Report raw category counts and the confusion matrix alongside kappa. Do not compare heuristic auto-labels with a human as inter-annotator agreement.

## Instructions

1. Provide `annotation_sheet_annotator1.csv` and `annotation_sheet_annotator2.csv` separately; each is independently shuffled and has blank annotation columns.
2. Before labeling, verify each candidate answer against its cited/source PDF. `gold_answers.csv` and source notes may contain draft labels; do not treat them as authority without checking.
3. Use correctness values `{CORRECTNESS}` and evidence-support values `{EVIDENCE}`.
4. Record a verbatim support quote and page/section for every evidence judgment. Use `NO_CITATION` only when the answer supplies no citation; distinguish that from unverified support.
5. After independent completion, calculate agreement by joining on `record_id`; do not resolve disagreements until after the independent labels are locked.
6. Preserve both completed sheets. No label, quote, rationale, or agreement number is generated by this template.
"""
    REPORT.write_text(report, encoding="utf-8")
    print(f"items={len(catalog)}; annotator1=0 labels; annotator2=0 labels; status=PENDING HUMAN INPUT")


if __name__ == "__main__":
    main()
