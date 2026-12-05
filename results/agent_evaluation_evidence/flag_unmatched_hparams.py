"""Flag every generated hyperparameter with no matched paper-text line."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "newpapers_hparams_for_review.csv"
OUTPUT = ROOT / "results" / "newpapers_hparams_manual_flags.csv"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with SOURCE.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {SOURCE}")
        fields = [*reader.fieldnames, "manual_review_status"]
        rows = list(reader)
    unmatched = 0
    with OUTPUT.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            no_line = "(no matching line found)" in row.get("paper_text_lines", "")
            row["manual_review_status"] = (
                "MANUAL_VERIFICATION_REQUIRED" if no_line else "MATCH_FOUND_CHECK_VALUE"
            )
            unmatched += no_line
            writer.writerow(row)
    if unmatched != 79:
        raise ValueError(f"Expected 79 unmatched rows; found {unmatched}")
    print(f"rows={len(rows)}; manually flagged={unmatched}; output={OUTPUT}")


if __name__ == "__main__":
    main()
