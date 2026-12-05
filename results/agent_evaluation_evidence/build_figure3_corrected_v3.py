"""Corrected retest label normalization for the Phase 5 chart."""
from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
module = runpy.run_path(str(ROOT / "results" / "agent_evaluation_evidence" / "build_revised_figures.py"))
pdf = ROOT / "results" / "revised_figures" / "vector" / "figure3_revised_vector_v3.pdf"
png = ROOT / "results" / "revised_figures" / "screenshots" / "figure3_revised_screenshot_v3.png"
report = ROOT / "results" / "figure_quality_report_v3.md"
for path in (pdf, png, report):
    if path.exists():
        raise FileExistsError(path)
module["figure3"](pdf)
doc = module["fitz"].open(pdf)
pix = doc[0].get_pixmap(matrix=module["fitz"].Matrix(4, 4), alpha=False)
pix.save(png)
doc.close()
_, after = module["collect_test_totals"]()
systems = ("SENTRA-AI", "Single-prompt", "RAG-only")
counts = {s: [0, 0] for s in systems}
for (_, _, system), (passed, total) in after.items():
    if system in counts:
        counts[system][0] += passed
        counts[system][1] += total
lines = [
    "# Figure quality correction (version 3)",
    "",
    "This supersedes the first Figure 3 output and its v2 correction; all earlier generated versions remain preserved. A second post-render check found the Phase 5 CSV uses lowercase directory names for systems. The correction now normalizes both stored and retested labels.",
    "",
    "| System | Retested passes / tests |",
    "|---|---:|",
]
for s in systems:
    lines.append(f"| {s} | {counts[s][0]} / {counts[s][1]} |")
lines += [
    "",
    "Artifacts:",
    "- `revised_figures/vector/figure3_revised_vector_v3.pdf`",
    "- `revised_figures/screenshots/figure3_revised_screenshot_v3.png`",
    "",
    "Transformer/SENTRA-AI run 1 remains unresolved: historical 10/10; the saved project returns 3/10 under both pre-edit and current harnesses.",
]
report.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("retested_totals", counts)
