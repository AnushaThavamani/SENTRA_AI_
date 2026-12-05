"""Agreement between auto_label and my_label in results/manual_review.csv.

Compares the heuristic auto_label with the human my_label.  While my_label is
empty (the expected state until the reviewer fills it in), the script prints
PENDING and makes no estimate.  No labels are generated or simulated here.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

DEFAULT_FILE = Path("results/manual_review.csv")


def cohen_kappa(a: list[str], b: list[str]) -> tuple[float, float]:
    n = len(a)
    agree = sum(x == y for x, y in zip(a, b))
    po = agree / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if pe >= 1.0:
        return po, float("nan")
    return po, (po - pe) / (1.0 - pe)


def report(path: Path) -> None:
    print(f"\n=== {path}")
    if not path.exists():
        print("PENDING: file not found")
        return
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("PENDING: no rows")
        return
    if "auto_label" not in rows[0] or "my_label" not in rows[0]:
        print("PENDING: auto_label / my_label columns are missing")
        return
    paired = [(r["auto_label"].strip(), r["my_label"].strip()) for r in rows]
    paired = [(a, b) for a, b in paired if a and b]
    n = len(paired)
    if n == 0:
        print("PENDING: my_label is empty (auto vs human agreement not yet computable)")
        return
    a = [x for x, _ in paired]
    b = [y for _, y in paired]
    po, kappa = cohen_kappa(a, b)
    print(f"Labelled rows         : {len(rows)}")
    print(f"Rows with my_label    : {n}")
    print(f"Percent agreement     : {100.0 * po:.2f}%")
    print(f"Cohen's kappa         : {'n/a (pe=1)' if kappa != kappa else f'{kappa:.4f}'}")
    print("auto_label counts     : " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(a).items())))
    print("my_label counts       : " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(b).items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", type=Path,
                    help="manual_review CSV files (default: results/manual_review.csv)")
    args = ap.parse_args()
    files = args.files or [DEFAULT_FILE]
    for path in files:
        report(path)
    print("\nNOTE: PENDING means my_label has not been filled in by the reviewer. "
          "Agreement is never estimated from auto labels alone.")


if __name__ == "__main__":
    main()
