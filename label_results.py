"""Auto-label SENTRA-AI / baseline result rows against results/gold_answers.csv.

Labels are SUGGESTIONS ONLY.  human_label and annotator2_label are deliberately
left empty for independent human annotation.
"""
from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path

ABSTAIN_PATTERNS = [
    "does not contain", "do not contain", "does not provide", "do not provide",
    "does not specify", "do not specify", "does not mention", "do not mention",
    "does not state", "do not state", "does not report", "do not report",
    "does not identify", "do not identify", "does not give", "do not give",
    "not specified", "not mentioned", "not stated", "not reported",
    "not provided", "not available", "not given", "cannot find", "can't find",
    "cannot determine", "can't determine", "unable to find", "unable to determine",
    "insufficient evidence", "not enough information", "no information",
    "no evidence", "not discussed", "not in the paper", "not present in the provided",
    "the provided context does not", "the evidence does not", "the provided evidence does not",
    "uploaded documents do not provide", "does not appear in the paper",
]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    repl = {"\u00d7": "x", "\u2212": "-", "\u2013": "-", "\u2014": "-",
            "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
            "\u2264": "<=", "\u2265": ">=", "\u221a": "sqrt"}
    for a, b in repl.items():
        text = text.replace(a, b)
    text = text.lower()
    text = re.sub(r"\\(?:text|mathrm|mathbf|left|right)\s*", "", text)
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)          # 2,048 -> 2048
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:x|\*)\s*10\s*\^?\s*\(?\s*([+-]?\d+)\s*\)?", r"\1e\2", text)
    text = re.sub(r"\b10\s*\^?\s*\(?\s*([+-]?\d+)\s*\)?", r"1e\1", text)
    def _small_decimal(m: re.Match) -> str:
        value = float(m.group(0))
        if value and abs(value) < 0.001:
            return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e")
        return m.group(0)
    text = re.sub(r"\b\d+\.\d+\b", _small_decimal, text)
    text = re.sub(r"(?:reduced|decreased) by (?:a factor of )?10\b", "divided by 10", text)
    text = text.replace("tiny", "small").replace("larger", "large").replace("smaller", "small")
    text = text.replace("pushing", "push").replace("pushes", "push")
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:x|\*)\s*(\d+(?:\.\d+)?)\b", r"\1x\2", text)
    words = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
             "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
    for w, d in words.items():
        text = re.sub(rf"\b{w}\b", d, text)
    text = re.sub(r"\blayers\b", "layer", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_abstention(answer: str) -> bool:
    a = normalize(answer)
    return any(p in a for p in ABSTAIN_PATTERNS)


def _term_satisfied(term: str, ntext: str) -> bool:
    term = normalize(term).strip(" .;")
    if not term:
        return False
    if " or " in term:
        return any(_term_satisfied(part, ntext) for part in term.split(" or "))
    # Formula-like keys: compare a compact form.
    if "=" in term or ("(" in term and ")" in term):
        compact_term = re.sub(r"\s+", "", term)
        compact_text = re.sub(r"\s+", "", ntext)
        if compact_term in compact_text:
            return True
    tokens = re.findall(r"[a-z0-9]+(?:[.eE][+-]?[0-9]+)?", term)
    if not tokens:
        return False
    if term in ntext:
        return True
    # All key tokens must be present as whole tokens (order-independent).
    return all(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", ntext) for t in tokens)


def _count_occurrences(term: str, ntext: str) -> int:
    term = normalize(term).strip(" .;")
    if not term:
        return 0
    if " or " in term:
        return max((_count_occurrences(p, ntext) for p in term.split(" or ")), default=0)
    if "x" in term and re.fullmatch(r"\d+x\d+", term):
        return len(re.findall(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", ntext))
    return 1 if _term_satisfied(term, ntext) else 0


def key_coverage(expected: str, answer: str) -> tuple[int, int]:
    parts = [p.strip() for p in expected.split(";") if p.strip()]
    if not parts:
        return 0, 0
    ntext = normalize(answer)
    needed = {}
    for p in parts:
        needed[p] = needed.get(p, 0) + 1
    hit = 0
    for p, need in needed.items():
        hit += min(_count_occurrences(p, ntext), need)
    return hit, len(parts)


def label_row(answer: str, answerable: bool, expected: str, failed: bool) -> tuple[str, str]:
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


def gold_map(path: Path) -> dict[tuple[str, str, str], dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return {(r["paper"], r["set"], r["q_no"]): r for r in rows}


def label_file(src: Path, dst: Path, set_no: str) -> int:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="set_no", default="1")
    args = ap.parse_args()
    label_file(Path(args.src), Path(args.out), args.set_no)


if __name__ == "__main__":
    main()
