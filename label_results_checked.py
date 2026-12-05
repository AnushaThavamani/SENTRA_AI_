"""COPY of label_results.py with improved refusal detection. Original untouched."""
from __future__ import annotations
import argparse
import csv
import re
import sys
from pathlib import Path

# Load original module under a private name to reuse helpers.
import importlib.util
_spec = importlib.util.spec_from_file_location("_orig_label", "label_results.py")
_orig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_orig)

# Capture the ORIGINAL abstention detector before any patching.
_ORIG_IS_ABSTENTION = _orig.is_abstention
normalize = _orig.normalize
key_coverage = _orig.key_coverage
gold_map = _orig.gold_map

EXTRA_REFUSAL_PATTERNS = [
    "no mention", "does not contain", "does not include", "insufficient",
    "not sufficient", "not enough", "not contain", "not present", "not discussed",
    "not in the", "cannot be determined", "cannot be answered", "unable to answer",
    "no data", "does not appear",
]
REFUSAL_REGEX = re.compile(
    r"(no mention|does not contain|does not include|insufficient|not sufficient|"
    r"not enough|not contain|not present|not discussed|not in the (paper|context|text|provided|evidence)|"
    r"cannot be (determined|answered|found)|unable to (answer|determine|find)|"
    r"no (information|evidence|data)|not found|does not appear)"
)

def is_abstention(answer: str) -> bool:
    if _ORIG_IS_ABSTENTION(answer):
        return True
    a = normalize(answer)
    if any(p in a for p in EXTRA_REFUSAL_PATTERNS):
        return True
    if REFUSAL_REGEX.search(a):
        return True
    return False

def label_row(answer, answerable, expected, failed):
    if failed:
        return "FAILED (not scored)", ""
    abstained = is_abstention(answer)
    if answerable:
        hit, total = key_coverage(expected, answer)
        if total and hit == total:
            return "correct", ""
        if abstained and hit == 0:
            return "incorrect_refusal", ""
        if hit > 0:
            return "partial", ""
        return "wrong", ""
    if abstained:
        return "correct_abstention", ""
    return "answered_unanswerable", "POSSIBLE HALLUCINATION"

def label_file(src, dst, set_no):
    gold = gold_map(Path("results/gold_answers.csv"))
    with src.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    fields += [c for c in ("auto_label", "hallucination_flag", "human_label", "annotator2_label") if c not in fields]
    counts = {}
    for r in rows:
        g = gold.get((r.get("paper", ""), set_no, str(r.get("q_no", ""))), {})
        answerable = (g.get("answerable", r.get("answerable", "no")) == "yes")
        expected = g.get("expected_terms", "")
        status = str(r.get("status", "")).upper()
        failed = (r.get("answer", "").strip().upper() == "LLM_FAILED"
                  or status == "LLM_FAILED"
                  or not r.get("answer", "").strip())
        lab, flag = label_row(r.get("answer", ""), answerable, expected, failed)
        r["auto_label"] = lab
        r["hallucination_flag"] = flag
        r["human_label"] = ""
        r["annotator2_label"] = ""
        counts[lab] = counts.get(lab, 0) + 1
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{src} -> {dst}: {len(rows)} rows; {counts}")
    return len(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="set_no", default="1")
    args = ap.parse_args()
    label_file(Path(args.src), Path(args.out), args.set_no)
