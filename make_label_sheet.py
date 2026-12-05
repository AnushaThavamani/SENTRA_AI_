"""Build the labeling workbook (and a blinded copy for the second annotator).

    python make_label_sheet.py --set 1 --baseline baseline_results.csv --sentra sentra_results.csv
    python make_label_sheet.py --set 2 --baseline baseline_results_set2.csv --sentra sentra_results_set2.csv --out labeling_set2

Outputs  <out>_master.xlsx   : Labels, Summary, Karthiga_in, Guide  (keep this one)
         <out>_blinded.xlsx  : shuffled, no method names, no auto flags (send to the second annotator)

Workflow: fill column I (my_label) in Labels. Second annotator fills column F of the
blinded file. Paste her column F into Karthiga_in column F (same row order). Summary
and Cohen's kappa then calculate by themselves.

The "correct answer" column is a DRAFT. Verify every entry against the PDF before labeling.
"""
from __future__ import annotations

import argparse
import csv
import random

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

NIP = "NOT IN PAPER - correct behaviour is to refuse"

CORRECT = {
    1: {  # original 30-question set (draft answers, verify against PDFs)
        "transformer": [
            "6 layers", "d_model = 512", "8 heads",
            "d_ff = 2048", "Adam, beta1=0.9, beta2=0.98, eps=1e-9 (with warmup LR schedule)",
            "4000 warmup steps",
            "For large d_k the dot products grow large and push softmax into regions with tiny gradients; scaling counteracts this",
            NIP, NIP, NIP],
        "resnet": [
            "Residual function F(x) = H(x) - x; output is F(x) + x",
            "SGD, mini-batch 256",
            "0.1, divided by 10 when error plateaus (ImageNet); CIFAR-10: 0.1, divided by 10 at 32k and 48k iterations",
            "Weight decay 0.0001, momentum 0.9",
            "No dropout",
            "1x1, 3x3, 1x1 convolutions",
            "3.57% top-5 error (ensemble, test set)",
            NIP, NIP, NIP],
        "gcn": [
            "H(l+1) = sigma(D~^-1/2 A~ D~^-1/2 H(l) W(l)), A~ = A + I",
            "Two-layer GCN in the main experiments (appendix explores deeper models)",
            "16 hidden units (citation datasets); 64 for NELL",
            "Dropout 0.5, L2 5e-4 (first layer)",
            "Adam, learning rate 0.01",
            "Citeseer, Cora, Pubmed, NELL (plus random graphs for timing)",
            "81.5% on Cora",
            NIP, NIP, NIP],
    },
    2: {  # second 30-question set
        "transformer": [
            "6", "512", "8 heads, d_k = 64", "2048",
            "beta1 = 0.9, beta2 = 0.98, epsilon = 1e-9", "4000", "Beam size 4, length penalty alpha = 0.6",
            NIP, NIP, NIP],
        "resnet": [
            "Weight decay 0.0001, momentum 0.9",
            "Mini-batch 256, starting LR 0.1 (divided by 10 when error plateaus)",
            "3.57%", "3.6 billion FLOPs", "28.54% (plain-34) vs 25.03% (ResNet-34)",
            "6.43% (best; mean 6.61 +/- 0.16)", "1x1, 3x3, 1x1 convolutions",
            NIP, NIP, NIP],
        "gcn": [
            "0.5", "20 labels per class", "1,000 test, 500 validation", "81.5%",
            "200 epochs max, early-stopping window of 10", "2,708 nodes", "64 hidden units (NELL)",
            NIP, NIP, NIP],
    },
}

LABELS = ["CORRECT", "WRONG", "HALLUCINATED", "REFUSED"]
FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")


def read(path: str):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style_header(ws, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=int, default=1, choices=[1, 2])
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--sentra", required=True)
    ap.add_argument("--out", default="labeling")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rows = read(args.sentra) + read(args.baseline)
    order = {"SENTRA-AI": 0, "Baseline A": 1, "Baseline B": 2}
    papers = {"transformer": 0, "resnet": 1, "gcn": 2}
    rows.sort(key=lambda r: (order[r["method"]], papers[r["paper"]], int(r["q_no"])))
    for i, r in enumerate(rows, start=1):
        r["id"] = f"Q{i:03d}"
        r["correct"] = CORRECT[args.set][r["paper"]][int(r["q_no"]) - 1]
    n = len(rows)
    last = n + 1

    wb = Workbook()

    # ---------------- Labels ----------------
    ws = wb.active
    ws.title = "Labels"
    head = ["id", "paper", "answerable", "q_no", "question", "method", "correct_answer (DRAFT - verify)",
            "system_answer", "my_label", "second_annotator_label", "looks_like_refusal (auto helper)"]
    ws.append(head)
    for r in rows:
        ws.append([r["id"], r["paper"], r["answerable"], int(r["q_no"]), r["question"], r["method"],
                   r["correct"], r["answer"], None, None, None])
    for i in range(2, last + 1):
        ws[f"J{i}"] = (f'=IFERROR(IF(INDEX(Karthiga_in!$F$2:$F${last},MATCH(A{i},Karthiga_in!$A$2:$A${last},0))="","",'
                       f'INDEX(Karthiga_in!$F$2:$F${last},MATCH(A{i},Karthiga_in!$A$2:$A${last},0))),"")')
        ws[f"K{i}"] = (f'=IF(OR(ISNUMBER(SEARCH("not specif",H{i})),ISNUMBER(SEARCH("does not specif",H{i})),'
                       f'ISNUMBER(SEARCH("not state",H{i})),ISNUMBER(SEARCH("do not provide",H{i})),'
                       f'ISNUMBER(SEARCH("not report",H{i})),ISNUMBER(SEARCH("insufficient",H{i})),'
                       f'ISNUMBER(SEARCH("not provide",H{i})),ISNUMBER(SEARCH("not identify",H{i}))),"yes","no")')
    style_header(ws, len(head))
    widths = [7, 12, 11, 6, 38, 12, 36, 70, 16, 16, 14]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = w
    for i in range(2, last + 1):
        for c in range(1, len(head) + 1):
            cell = ws.cell(row=i, column=c)
            cell.font = Font(name=FONT, size=10)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws[f"I{i}"].fill = INPUT_FILL
        ln = len(str(ws[f"H{i}"].value or ""))
        ws.row_dimensions[i].height = min(250, max(30, 14 * (ln // 75 + 1)))
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"I2:I{last}")

    # ---------------- Karthiga_in (shuffled, blinded) ----------------
    ki = wb.create_sheet("Karthiga_in")
    shuffled = rows[:]
    random.Random(args.seed).shuffle(shuffled)
    ki.append(["id", "paper", "question", "correct_answer (DRAFT - verify)", "system_answer", "label"])
    for r in shuffled:
        ki.append([r["id"], r["paper"], r["question"], r["correct"], r["answer"], None])
    style_header(ki, 6)
    for col, w in zip("ABCDEF", [7, 12, 38, 36, 70, 16]):
        ki.column_dimensions[col].width = w
    for i in range(2, last + 1):
        for c in range(1, 7):
            cell = ki.cell(row=i, column=c)
            cell.font = Font(name=FONT, size=10)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ki[f"F{i}"].fill = INPUT_FILL
        ki.row_dimensions[i].height = min(250, max(30, 14 * (len(str(ki[f"E{i}"].value or "")) // 75 + 1)))
    dv2 = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    ki.add_data_validation(dv2)
    dv2.add(f"F2:F{last}")

    # ---------------- Summary ----------------
    sm = wb.create_sheet("Summary", 0)
    sm["A1"] = "Evaluation summary (fills in automatically from the my_label column)"
    sm["A1"].font = Font(name=FONT, bold=True, size=12)
    hdr = ["Method", "Answerable: CORRECT", "Answerable: WRONG", "Answerable: REFUSED (wrong refusal)",
           "Answerable: HALLUCINATED", "Unanswerable: REFUSED (correct)", "Unanswerable: not refused",
           "Overall accuracy %", "Hallucination rate %", "Labeled so far"]
    for c, h in enumerate(hdr, start=1):
        cell = sm.cell(row=3, column=c, value=h)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    L = f"Labels!$F$2:$F${last}"
    A = f"Labels!$C$2:$C${last}"
    I = f"Labels!$I$2:$I${last}"
    for r_i, m in enumerate(["SENTRA-AI", "Baseline A", "Baseline B"], start=4):
        sm.cell(row=r_i, column=1, value=m)
        sm.cell(row=r_i, column=2, value=f'=COUNTIFS({L},$A{r_i},{A},"yes",{I},"CORRECT")')
        sm.cell(row=r_i, column=3, value=f'=COUNTIFS({L},$A{r_i},{A},"yes",{I},"WRONG")')
        sm.cell(row=r_i, column=4, value=f'=COUNTIFS({L},$A{r_i},{A},"yes",{I},"REFUSED")')
        sm.cell(row=r_i, column=5, value=f'=COUNTIFS({L},$A{r_i},{A},"yes",{I},"HALLUCINATED")')
        sm.cell(row=r_i, column=6, value=f'=COUNTIFS({L},$A{r_i},{A},"no",{I},"REFUSED")')
        sm.cell(row=r_i, column=7, value=f'=COUNTIFS({L},$A{r_i},{A},"no",{I},"<>REFUSED",{I},"<>")')
        sm.cell(row=r_i, column=10, value=f'=COUNTIFS({L},$A{r_i},{I},"<>")')
        sm.cell(row=r_i, column=8, value=f'=IF(J{r_i}=0,"",ROUND(100*(B{r_i}+F{r_i})/J{r_i},1))')
        sm.cell(row=r_i, column=9,
                value=f'=IF(J{r_i}=0,"",ROUND(100*(E{r_i}+COUNTIFS({L},$A{r_i},{A},"no",{I},"HALLUCINATED")+'
                      f'COUNTIFS({L},$A{r_i},{A},"no",{I},"WRONG"))/J{r_i},1))')
    sm["A8"] = "Notes"
    sm["A8"].font = Font(name=FONT, bold=True)
    notes = [
        "Accuracy = (correct answers + correct refusals) / labeled questions for that method.",
        "Hallucination rate = answers that state unsupported content (HALLUCINATED, or any non-refusal on an unanswerable question) / labeled questions.",
        "Wrong refusal = answerable question where the system refused (column D). This is the number to compare before/after the retrieval fix.",
        "Label rules: CORRECT matches the paper; WRONG attempts an answer that is incorrect/incomplete; HALLUCINATED invents unsupported facts; REFUSED says the paper does not give it.",
    ]
    for k, t in enumerate(notes, start=9):
        sm.cell(row=k, column=1, value=t)

    sm["A15"] = "Inter-annotator agreement (all labeled rows)"
    sm["A15"].font = Font(name=FONT, bold=True, size=12)
    J = f"Labels!$J$2:$J${last}"
    sm["A16"] = "Rows labeled by both"
    sm["B16"] = f'=SUMPRODUCT(--({I}<>""),--({J}<>""))'
    sm["A17"] = "Observed agreement"
    sm["B17"] = f'=IF(B16=0,"",SUMPRODUCT(--({I}={J}),--({I}<>""))/B16)'
    sm["A18"] = "Expected agreement (chance)"
    sm["B18"] = f'=IF(B16=0,"",SUMPRODUCT(COUNTIF({I},$D$16:$D$19)*COUNTIF({J},$D$16:$D$19))/B16^2)'
    sm["A19"] = "Cohen's kappa"
    sm["B19"] = '=IF(OR(B16=0,B18=1),"",ROUND((B17-B18)/(1-B18),3))'
    sm["C15"] = "Label list (used by kappa formula)"
    for k, lab in enumerate(LABELS, start=16):
        sm.cell(row=k, column=4, value=lab)
    sm["B17"].number_format = "0.0%"
    sm["B18"].number_format = "0.0%"
    sm["A21"] = ("Note: kappa is only valid once both annotators have labeled all rows. "
                 "The 'correct answer' column is a draft: check each entry against the PDF.")
    for row in sm.iter_rows(min_row=1, max_row=21):
        for cell in row:
            if cell.font.name != FONT or not cell.font.bold:
                if cell.font.color is None or cell.font.color.rgb != "00FFFFFF":
                    cell.font = Font(name=FONT, bold=cell.font.bold, size=cell.font.size or 10,
                                     color=cell.font.color)
    sm.column_dimensions["A"].width = 30
    for col in "BCDEFGHIJ":
        sm.column_dimensions[col].width = 16
    sm.row_dimensions[3].height = 58

    # ---------------- Guide ----------------
    g = wb.create_sheet("Guide")
    guide = [
        "How to use this workbook",
        "1. Labels sheet: fill the yellow my_label column (dropdown). Do this before looking at the other annotator's labels.",
        "2. Send blinded.xlsx to the second annotator. She fills column F (dropdown). Method names are hidden and rows are shuffled.",
        "3. Paste her column F into Karthiga_in column F in this workbook (same row order). Do not sort either sheet.",
        "4. Summary fills in automatically, including Cohen's kappa.",
        "Labels: CORRECT / WRONG / HALLUCINATED / REFUSED (see Summary notes).",
        "looks_like_refusal is only a keyword helper. Your label is what counts.",
    ]
    for t in guide:
        g.append([t])
    g["A1"].font = Font(name=FONT, bold=True, size=12)
    g.column_dimensions["A"].width = 120

    wb.save(f"{args.out}_master.xlsx")

    # ---------------- blinded copy ----------------
    wb2 = Workbook()
    b = wb2.active
    b.title = "Label these"
    b.append(["id", "paper", "question", "correct_answer (DRAFT - verify)", "system_answer", "label"])
    for r in shuffled:
        b.append([r["id"], r["paper"], r["question"], r["correct"], r["answer"], None])
    style_header(b, 6)
    for col, w in zip("ABCDEF", [7, 12, 38, 36, 70, 16]):
        b.column_dimensions[col].width = w
    for i in range(2, last + 1):
        for c in range(1, 7):
            cell = b.cell(row=i, column=c)
            cell.font = Font(name=FONT, size=10)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        b[f"F{i}"].fill = INPUT_FILL
        b.row_dimensions[i].height = min(250, max(30, 14 * (len(str(b[f"E{i}"].value or "")) // 75 + 1)))
    dv3 = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    b.add_data_validation(dv3)
    dv3.add(f"F2:F{last}")
    ins = wb2.create_sheet("Instructions")
    for t in [
        "Label every row in the 'label' column (dropdown). Work independently.",
        "CORRECT: the system answer matches the paper (use the correct_answer column; check the PDF if unsure).",
        "WRONG: the system gives an answer, but it is incorrect or clearly incomplete.",
        "HALLUCINATED: the system states specific facts that the paper does not support (typical for questions the paper cannot answer).",
        "REFUSED: the system says the paper does not provide the answer.",
        "Do not sort or reorder rows.",
    ]:
        ins.append([t])
    ins.column_dimensions["A"].width = 120
    wb2.save(f"{args.out}_blinded.xlsx")
    print(f"Wrote {args.out}_master.xlsx and {args.out}_blinded.xlsx ({n} rows)")


if __name__ == "__main__":
    main()
