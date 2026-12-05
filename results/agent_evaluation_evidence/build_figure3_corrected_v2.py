"""Create a corrected, uniquely named Figure 3 after post-render QA."""
from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
module = runpy.run_path(str(ROOT / "results" / "agent_evaluation_evidence" / "build_revised_figures.py"))
pdf = ROOT / "results" / "revised_figures" / "vector" / "figure3_revised_vector_v2.pdf"
png = ROOT / "results" / "revised_figures" / "screenshots" / "figure3_revised_screenshot_v2.png"
report = ROOT / "results" / "figure_quality_report_v2.md"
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
    "# Figure quality correction (version 2)",
    "",
    "This correction supersedes the first generated Figure 3 screenshot/vector in `figure_quality_report.md`; those files are preserved as requested.",
    "",
    "A post-render check found that the first chart did not normalize the stored project-system directory names (`sentra`, `single_prompt`, `rag_only`) to the CSV labels. Its retest bars consequently displayed `0/0`. The corrected Figure 3 normalizes these labels and shows:",
    "",
    "| System | Retested passes / tests |",
    "|---|---:|",
]
for s in systems:
    lines.append(f"| {s} | {counts[s][0]} / {counts[s][1]} |")
lines += [
    "",
    "The warning about Transformer/SENTRA-AI run 1 is split over two lines so it fits the chart page. Corrected artifacts:",
    "",
    "- `revised_figures/vector/figure3_revised_vector_v2.pdf`",
    "- `revised_figures/screenshots/figure3_revised_screenshot_v2.png`",
    "",
    "The 10/10 historical test record remains unreconciled; both preserved and current harnesses reproduced 3/10 on that saved project. The comparison remains diagnostic, not a validated before/after score.",
]
report.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("retested_totals", counts)
