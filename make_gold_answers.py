"""Create results/gold_answers.csv from the supplied IConSCEPT answer key.

Only the supplied key is encoded here.  For questions 8-10 of each paper the
correct behaviour is ABSTAIN (the fact is not in that paper).
"""
from __future__ import annotations

import csv
from pathlib import Path

from run_baselines import get_questions

# (paper, set, q_no) -> required answer key.  ";" means ALL parts required.
# An explicit "or" inside a key means either alternative is acceptable.
GOLD = {
    ("transformer", 1, 1): "6",
    ("transformer", 1, 2): "512",
    ("transformer", 1, 3): "8",
    ("transformer", 1, 4): "2048",
    ("transformer", 1, 5): "Adam;0.9;0.98;1e-9",
    ("transformer", 1, 6): "4000",
    ("transformer", 1, 7): "large dot products push softmax into tiny gradients",
    ("resnet", 1, 1): "residual function F(x)=H(x)-x",
    ("resnet", 1, 2): "SGD;256",
    ("resnet", 1, 3): "0.1;divided by 10",
    ("resnet", 1, 4): "0.0001;0.9",
    ("resnet", 1, 5): "no dropout",
    ("resnet", 1, 6): "1x1;3x3;1x1",
    ("resnet", 1, 7): "3.57",
    ("gcn", 1, 1): "normalized adjacency propagation with ReLU",
    ("gcn", 1, 2): "two layers",
    ("gcn", 1, 3): "16",
    ("gcn", 1, 4): "0.5;5e-4",
    ("gcn", 1, 5): "Adam;0.01",
    ("gcn", 1, 6): "Citeseer;Cora;Pubmed;NELL",
    ("gcn", 1, 7): "81.5",
    ("transformer", 2, 1): "6",
    ("transformer", 2, 2): "512",
    ("transformer", 2, 3): "8;64",
    ("transformer", 2, 4): "2048",
    ("transformer", 2, 5): "0.9;0.98;1e-9",
    ("transformer", 2, 6): "4000",
    ("transformer", 2, 7): "beam 4;0.6",
    ("resnet", 2, 1): "0.0001;0.9",
    ("resnet", 2, 2): "256;0.1",
    ("resnet", 2, 3): "3.57",
    ("resnet", 2, 4): "3.6 billion",
    ("resnet", 2, 5): "28.54;25.03",
    ("resnet", 2, 6): "6.43 or 6.61",
    ("resnet", 2, 7): "1x1;3x3;1x1",
    ("gcn", 2, 1): "0.5",
    ("gcn", 2, 2): "20",
    ("gcn", 2, 3): "1000;500",
    ("gcn", 2, 4): "81.5",
    ("gcn", 2, 5): "200;10",
    ("gcn", 2, 6): "2708",
    ("gcn", 2, 7): "64",
}


def main() -> None:
    out = Path("results/gold_answers.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for set_no in (1, 2):
        for paper, questions in get_questions(set_no).items():
            for q_no, question in enumerate(questions, start=1):
                answerable = q_no <= 7
                key = GOLD.get((paper, set_no, q_no), "")
                if answerable and not key:
                    raise SystemExit(f"Missing gold key for {paper} set{set_no} Q{q_no}")
                rows.append({
                    "paper": paper,
                    "set": set_no,
                    "q_no": q_no,
                    "answerable": "yes" if answerable else "no",
                    "question": question,
                    "expected_terms": key,
                    "expected_answer": key if answerable else "ABSTAIN (not in this paper)",
                    "source_note": "Supplied IConSCEPT-2026 answer key; human-checked",
                })
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
