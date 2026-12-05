"""Recreate manuscript figures as vector PDFs and render screenshot PNGs."""
from __future__ import annotations

import csv
import io
from pathlib import Path
import zipfile
from xml.etree import ElementTree as ET

import fitz
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[2]
DOCX = ROOT / "SENTRA-AI_IConSECPT-2026.docx"
OUT = ROOT / "results" / "revised_figures"
VECTOR = OUT / "vector"
SCREENSHOTS = OUT / "screenshots"

PAGE_W = 3.3 * 72


def new_pdf(path: Path, height: float):
    if path.exists():
        raise FileExistsError(path)
    return canvas.Canvas(str(path), pagesize=(PAGE_W, height), pageCompression=1)


def centered(c, text, x, y, font="Helvetica", size=8, color="#263445"):
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    c.drawCentredString(x, y, text)


def box(c, x, y, w, h, title, detail, fill):
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor("#30465e"))
    c.setLineWidth(1)
    c.roundRect(x, y, w, h, 7, fill=1, stroke=1)
    centered(c, title, x + w / 2, y + h - 17, "Helvetica-Bold", 9)
    for i, line in enumerate(detail):
        centered(c, line, x + w / 2, y + h - 31 - i * 10, "Helvetica", 7.2, "#334155")


def arrow(c, x1, y1, x2, y2, label=None):
    c.setStrokeColor(HexColor("#334155"))
    c.setFillColor(HexColor("#334155"))
    c.setLineWidth(1.2)
    c.line(x1, y1, x2, y2)
    c.line(x2, y2, x2 - 3, y2 + 5)
    c.line(x2, y2, x2 + 3, y2 + 5)
    if label:
        centered(c, label, (x1 + x2) / 2 + 26, (y1 + y2) / 2, "Helvetica-Oblique", 6.5)


def figure1(path: Path):
    h = 7.3 * 72
    c = new_pdf(path, h)
    centered(c, "SENTRA-AI paper-to-code workflow", PAGE_W / 2, h - 20, "Helvetica-Bold", 10)
    x, w, bh = 22, PAGE_W - 44, 49
    stages = [
        ("Research paper PDF", ["page-level text extraction"], "#f5f7fa"),
        ("Domain Gateway", ["ML/document relevance and task-scope decision"], "#eaf1fb"),
        ("Research Agent + session RAG", ["page-aware chunks; source/page provenance"], "#e9f5ed"),
        ("Evidence Guardrail", ["requirement checks; bounded retries (K <= 3)"], "#fff3e5"),
        ("Code Agent", ["architecture detection; modular PyTorch files"], "#f2eafb"),
        ("ML Testing Agent", ["10 local structural and runtime checks"], "#e7f5f2"),
    ]
    ys = [h - 85 - i * 74 for i in range(len(stages))]
    for (title, detail, fill), y in zip(stages, ys):
        box(c, x, y, w, bh, title, detail, fill)
    for i in range(len(ys) - 1):
        arrow(c, PAGE_W / 2, ys[i], PAGE_W / 2, ys[i + 1] + bh)
    # Explicit non-generation outcomes from the evidence checks.
    c.setFillColor(HexColor("#fae8e8"))
    c.setStrokeColor(HexColor("#9b3c3c"))
    c.roundRect(x + 13, 30, w - 26, 34, 5, fill=1, stroke=1)
    centered(c, "Unsupported domain / unresolved evidence -> halt; no code generation", PAGE_W / 2, 43, size=6.2)
    centered(c, "Domain Gateway and Evidence Guardrail are distinct control stages.", PAGE_W / 2, 16, "Helvetica-Oblique", 6.5, "#555555")
    c.showPage()
    c.save()


def figure2(path: Path):
    h = 6.2 * 72
    c = new_pdf(path, h)
    centered(c, "Evidence Guardrail decision flow", PAGE_W / 2, h - 20, "Helvetica-Bold", 10)
    x, w, bh = 27, PAGE_W - 54, 44
    ys = [h - 90, h - 170, h - 258, h - 346]
    box(c, x, ys[0], w, bh, "Draft ML specification", ["requirements are assessed separately"], "#f5f7fa")
    box(c, x, ys[1], w, bh, "Retrieve targeted evidence", ["check support, context, and provenance"], "#eaf1fb")
    box(c, x, ys[2], w, bh, "All required claims supported?", ["yes: pass contract | no: retry if budget remains"], "#fff3e5")
    box(c, x, ys[3], w, bh, "Retry (up to Kmax = 3)", ["re-query and reassess unresolved requirements"], "#e9f5ed")
    for i in range(3):
        arrow(c, PAGE_W / 2, ys[i], PAGE_W / 2, ys[i + 1] + bh)
    # Halt path on the right, with a legible label and explicit outcome.
    hx, hy, hw, hh = x + w - 94, 48, 94, 53
    c.setFillColor(HexColor("#fae8e8")); c.setStrokeColor(HexColor("#9b3c3c"))
    c.roundRect(hx, hy, hw, hh, 5, fill=1, stroke=1)
    centered(c, "UNRESOLVED", hx + hw / 2, hy + 32, "Helvetica-Bold", 7.5, "#7f1d1d")
    centered(c, "halt; no code", hx + hw / 2, hy + 18, size=7, color="#7f1d1d")
    arrow(c, x + w / 2 + 18, ys[3], hx + hw / 2, hy + hh)
    centered(c, "evidence absent or retry budget exhausted", PAGE_W / 2, 25, "Helvetica-Oblique", 6.4, "#555555")
    c.showPage(); c.save()


def collect_test_totals():
    before = {}
    system_names = {
        "sentra": "SENTRA-AI",
        "single_prompt": "Single-prompt",
        "rag_only": "RAG-only",
        "ragonly": "RAG-only",
    }
    for name in ("pipeline_tests_3repeat.csv", "pipeline_tests_ragonly.csv"):
        path = ROOT / "results" / name
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                key = (r["paper"], str(r["run"]), system_names.get(r["system"], r["system"]))
                before.setdefault(key, [0, 0])
                before[key][0] += int(r["passed"])
                before[key][1] += 1
    after = {}
    with (ROOT / "results" / "pipeline_tests_retested.csv").open(encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            key = (
                r["paper"],
                r["run"].removeprefix("run"),
                system_names.get(r["system"], system_names.get(r["system"].lower(), r["system"])),
            )
            after.setdefault(key, [0, 0])
            after[key][0] += int(r["passed"])
            after[key][1] += 1
    return before, after


def figure3(path: Path):
    h = 4.8 * 72
    c = new_pdf(path, h)
    centered(c, "Saved-project test outcomes", PAGE_W / 2, h - 22, "Helvetica-Bold", 10)
    centered(c, "Stored pre-retest record vs Phase 5 retest (9 runs/system)", PAGE_W / 2, h - 36, size=6.5, color="#555555")
    before, after = collect_test_totals()
    systems = ["SENTRA-AI", "Single-prompt", "RAG-only"]
    b = {s: [0, 0] for s in systems}; a = {s: [0, 0] for s in systems}
    for (paper, run, system), (passed, total) in before.items():
        if system in b:
            b[system][0] += passed; b[system][1] += total
    for (paper, run, system), (passed, total) in after.items():
        if system in a:
            a[system][0] += passed; a[system][1] += total
    left, right, bottom, top = 33, PAGE_W - 16, 105, h - 76
    c.setStrokeColor(HexColor("#58677a")); c.line(left, bottom, right, bottom); c.line(left, bottom, left, top)
    for tick in range(0, 101, 20):
        y = bottom + (top - bottom) * tick / 100
        c.setStrokeColor(HexColor("#e2e8f0")); c.line(left, y, right, y)
        c.setFillColor(HexColor("#334155")); c.setFont("Helvetica", 6.5); c.drawRightString(left - 4, y - 2, str(tick))
    c.saveState(); c.translate(10, (top + bottom) / 2); c.rotate(90)
    c.setFont("Helvetica", 7); c.drawCentredString(0, 0, "Test rows passed (%)")
    c.restoreState()
    slot = (right - left) / 3
    for i, system in enumerate(systems):
        xmid = left + slot * (i + 0.5)
        for j, (vals, color) in enumerate(((b[system], "#8293a7"), (a[system], "#3f78aa"))):
            pct = vals[0] / vals[1] * 100 if vals[1] else 0
            bw = 19
            x = xmid + (-22 if j == 0 else 3)
            y = bottom + (top - bottom) * pct / 100
            c.setFillColor(HexColor(color)); c.rect(x, bottom, bw, y - bottom, fill=1, stroke=0)
            c.setFillColor(HexColor("#24364b")); c.setFont("Helvetica", 6.3)
            c.drawCentredString(x + bw / 2, y + 3, f"{vals[0]}/{vals[1]}")
        centered(c, system, xmid, bottom - 14, size=6.5)
    c.setFillColor(HexColor("#8293a7")); c.rect(43, 35, 9, 7, fill=1, stroke=0)
    c.setFillColor(HexColor("#333333")); c.setFont("Helvetica", 6); c.drawString(55, 36, "stored")
    c.setFillColor(HexColor("#3f78aa")); c.rect(101, 35, 9, 7, fill=1, stroke=0)
    c.setFillColor(HexColor("#333333")); c.drawString(113, 36, "retested")
    centered(c, "Transformer/SENTRA run 1: stored 10/10 is unreconciled;", PAGE_W / 2, 24, "Helvetica-Oblique", 5.1, "#7f1d1d")
    centered(c, "both old and current harnesses reproduce 3/10.", PAGE_W / 2, 15, "Helvetica-Oblique", 5.1, "#7f1d1d")
    c.showPage(); c.save()


def audit_docx():
    W = "http://purl.oclc.org/ooxml/wordprocessingml/main"
    WP = "http://purl.oclc.org/ooxml/drawingml/wordprocessingDrawing"
    A = "http://purl.oclc.org/ooxml/drawingml/main"
    R = "http://purl.oclc.org/ooxml/officeDocument/relationships"
    with zipfile.ZipFile(DOCX) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
        relationships = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
        rels = {element.attrib["Id"]: element.attrib["Target"] for element in relationships}
        figures = []
        for inline in document.findall(f".//{{{WP}}}inline") + document.findall(f".//{{{WP}}}anchor"):
            blip = inline.find(f".//{{{A}}}blip")
            extent = inline.find(f"./{{{WP}}}extent")
            if blip is None:
                continue
            target = "word/" + rels[blip.attrib[f"{{{R}}}embed"]]
            image = Image.open(io.BytesIO(archive.read(target)))
            width_in = int(extent.attrib["cx"]) / 914400
            height_in = int(extent.attrib["cy"]) / 914400
            figures.append({
                "name": Path(target).name,
                "pixels": image.size,
                "display_inches": (width_in, height_in),
                "effective_dpi": (image.width / width_in, image.height / height_in),
            })
        tables = document.findall(f".//{{{W}}}tbl")
        table_info = []
        for table in tables:
            rows = table.findall(f"./{{{W}}}tr")
            sizes = []
            for run in table.findall(f".//{{{W}}}r"):
                sz = run.find(f"./{{{W}}}rPr/{{{W}}}sz")
                if sz is not None:
                    sizes.append(int(sz.attrib[f"{{{W}}}val"]) / 2)
            table_info.append({
                "rows": len(rows),
                "columns": len(rows[0].findall(f"./{{{W}}}tc")) if rows else 0,
                "explicit_font_pt": sorted(set(sizes)),
            })
        return figures, table_info


def main():
    if not OUT.exists():
        OUT.mkdir(parents=True)
    VECTOR.mkdir(exist_ok=True)
    SCREENSHOTS.mkdir(exist_ok=True)
    outputs = [VECTOR / f"figure{i}_revised_vector.pdf" for i in (1, 2, 3)]
    screenshots = [SCREENSHOTS / f"figure{i}_revised_screenshot.png" for i in (1, 2, 3)]
    if any(p.exists() for p in outputs + screenshots):
        raise FileExistsError("Refusing to overwrite an existing revised figure.")
    figure1(outputs[0]); figure2(outputs[1]); figure3(outputs[2])
    for pdf, png in zip(outputs, screenshots):
        doc = fitz.open(pdf)
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(4, 4), alpha=False)
        pix.save(png)
        doc.close()

    figures, tables = audit_docx()
    report_path = ROOT / "results" / "figure_quality_report.md"
    if report_path.exists():
        raise FileExistsError(report_path)
    lines = [
        "# IEEE figure and table quality audit",
        "",
        "Original manuscript and embedded media were preserved. Three replacement vector figures were created with page-scale typography and rendered to 4x PNG screenshots.",
        "",
        "## Existing embedded figure audit",
        "",
        "| Embedded file | Pixel dimensions | DOCX display size (in) | Effective resolution | Assessment |",
        "|---|---:|---:|---:|---|",
    ]
    for fig in figures:
        lines.append(
            f"| {fig['name']} | {fig['pixels'][0]} x {fig['pixels'][1]} | "
            f"{fig['display_inches'][0]:.2f} x {fig['display_inches'][1]:.2f} | "
            f"{fig['effective_dpi'][0]:.0f} x {fig['effective_dpi'][1]:.0f} dpi | "
            "Resolution is adequate for print; small labels/captions should still be checked at actual column scale. |"
        )
    lines += [
        "",
        "The source images are raster PNGs even though their effective resolutions are adequate. Figure 1 is the key architecture illustration and was recreated as vector PDF. Figures 2 and 3 were also redrawn to give consistent typography and a new empirical chart tied to locally stored test CSVs.",
        "",
        "## Replacement vector figures and screenshots",
        "",
        "| Figure | Vector source | Screenshot |",
        "|---|---|---|",
    ]
    for i in (1, 2, 3):
        lines.append(f"| {i} | `revised_figures/vector/figure{i}_revised_vector.pdf` | `revised_figures/screenshots/figure{i}_revised_screenshot.png` |")
    lines += [
        "",
        "Figure 3 reports stored pre-retest and Phase 5 retest test-row pass counts (9 projects/system, 10 tiers/project). It explicitly flags the unreconciled Transformer/SENTRA-AI run 1 historical score; do not cite it as a valid improvement or unchanged result.",
        "",
        "## Existing table audit",
        "",
        "| Table | Rows (including header) | Columns | Explicit run font sizes in XML |",
        "|---|---:|---:|---|",
    ]
    for i, table in enumerate(tables, 1):
        sizes = ", ".join(f"{n:g} pt" for n in table["explicit_font_pt"]) or "Inherited styles"
        lines.append(f"| {i} | {table['rows']} | {table['columns']} | {sizes} |")
    lines += [
        "",
        "Table I is a compact three-column test-tier table; Table II is a four-column metric comparison; Table III is a three-column timing table. This audit confirms structure but does not validate the underlying Table II results. Those values conflict with current local result records and are flagged for replacement/verification in the revised manuscript draft. Table text layout should be inspected in the target IEEE template after final typesetting; no original table was edited.",
        "",
        "## Scope",
        "",
        "The revised PDFs and screenshots are artifacts for replacement after author review, not edits to the source DOCX. Final actual-scale legibility should be confirmed in the publisher's compiled IEEE PDF because a DOCX rendering tool was unavailable in this environment.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("figures_created=3; screenshots_created=3")
    print("embedded_figures", figures)
    print("tables", tables)


if __name__ == "__main__":
    main()
