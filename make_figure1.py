"""Redraw Figure 1 as a clean vector PDF (reportlab) plus a PNG preview.

Flow: Domain Gateway -> Research Agent -> Evidence Guardrail -> Code Agent -> Testing Agent.
No screenshots and no bitmap content in the PDF.
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen import canvas

OUT = Path("results")
W, H = 4.6 * 72, 6.3 * 72
BOX_X, BOX_W, BOX_H = 22, 205, 50
TOP_Y, GAP = 382, 36
NODES = [
    ("Domain Gateway", "ML/AI relevance check"),
    ("Research Agent", "session RAG + page citations"),
    ("Evidence Guardrail", "bounded verification, K = 3"),
    ("Code Agent", "multi-file, SPEC / ASSUMED tags"),
    ("Testing Agent", "10 local dynamic ML tests"),
]
FILL = [HexColor("#E8F0FE"), HexColor("#E6F4EA"), HexColor("#FFF4E5"),
        HexColor("#F3E8FD"), HexColor("#E0F2F1")]
EDGE = [HexColor("#1A73E8"), HexColor("#188038"), HexColor("#B06000"),
        HexColor("#7B1FA2"), HexColor("#00796B")]


def draw(c: canvas.Canvas) -> None:
    c.setFillColor(HexColor("#FFFFFF"))
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(HexColor("#111111"))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(BOX_X, H - 30, "SENTRA-AI Architecture")

    ys = []
    for i, (title, note) in enumerate(NODES):
        y = TOP_Y - i * (BOX_H + GAP)
        ys.append(y)
        c.setFillColor(FILL[i])
        c.setStrokeColor(EDGE[i])
        c.setLineWidth(1.4)
        c.roundRect(BOX_X, y, BOX_W, BOX_H, 7, fill=1, stroke=1)
        c.setFillColor(HexColor("#111111"))
        c.setFont("Helvetica-Bold", 12.5)
        c.drawString(BOX_X + 11, y + 29, title)
        c.setFont("Helvetica", 8.2)
        c.setFillColor(HexColor("#333333"))
        c.drawString(BOX_X + 11, y + 12, note)

        # side note marker (keeps the main chain uncluttered)
        c.setFillColor(EDGE[i])
        c.circle(BOX_X + BOX_W + 9, y + BOX_H / 2, 2.4, fill=1, stroke=0)

    # arrows between boxes
    for i in range(len(ys) - 1):
        y_top = ys[i]
        y_bottom = ys[i + 1] + BOX_H
        x = BOX_X + BOX_W / 2
        c.setStrokeColor(HexColor("#555555"))
        c.setLineWidth(1.6)
        c.line(x, y_top, x, y_bottom + 6)
        c.setFillColor(HexColor("#555555"))
        p = c.beginPath()
        p.moveTo(x - 5, y_bottom + 7)
        p.lineTo(x + 5, y_bottom + 7)
        p.lineTo(x, y_bottom)
        p.close()
        c.drawPath(p, fill=1, stroke=0)

    c.setFont("Helvetica-Oblique", 7.6)
    c.setFillColor(HexColor("#555555"))
    c.drawString(BOX_X, 14, "Solid arrows show the execution order; annotations describe each stage.")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pdf = OUT / "fig1_architecture.pdf"
    c = canvas.Canvas(str(pdf), pagesize=(W, H))
    c.setTitle("SENTRA-AI architecture")
    draw(c)
    c.showPage()
    c.save()
    print(f"wrote {pdf}")

    import fitz
    doc = fitz.open(pdf)
    pix = doc[0].get_pixmap(dpi=300, alpha=False)
    png = OUT / "fig1_architecture.png"
    pix.save(str(png))
    doc.close()
    print(f"wrote {png} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    main()
