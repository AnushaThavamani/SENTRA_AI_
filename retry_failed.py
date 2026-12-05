"""Retry ONLY rows whose status/answer is LLM_FAILED.

The original row is never scored.  Each failed row is re-asked up to 3 times with
increasing waits.  Rows that still fail remain marked LLM_FAILED and are listed
separately at the end.

Examples
    python retry_failed.py --src results/baseline_results_set2.csv --out results/baseline_results_set2_retried.csv --set 2
    python retry_failed.py --src results/sentra_results_topk5_set1.csv --out results/sentra_results_topk5_set1_retried.csv --top-k 5
"""
from __future__ import annotations

import argparse
import csv
import logging
import shutil
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.agents import ResearchAgent
from llm_provider import call_llm as call_openrouter  # provider-agnostic; see llm_provider.py
from app.rag import SessionRAGManager

from run_baselines import (ModelNameCatcher, ask_llm, build_index, load_paper,
                           prompt_baseline_a, prompt_baseline_b, retrieve)
from run_sentra_eval import TrackedLLM


def is_failed(row: dict) -> bool:
    return (str(row.get("status", "")).strip().upper() == "LLM_FAILED"
            or str(row.get("answer", "")).strip().upper() == "LLM_FAILED")


def pdf_for(paper: str, args) -> str:
    return {"transformer": args.transformer, "resnet": args.resnet, "gcn": args.gcn}[paper]


def retry_baseline(row: dict, args, catcher: ModelNameCatcher, cache: dict) -> tuple[bool, str, str]:
    paper = row["paper"]
    if paper not in cache:
        full_text, chunks = load_paper(pdf_for(paper, args))
        from app.rag.embeddings import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
        cache[paper] = (full_text, chunks, build_index(chunks, embedder), embedder)
    full_text, chunks, index, embedder = cache[paper]
    if row.get("method") == "Baseline A":
        answer, model = ask_llm(prompt_baseline_a(full_text, row["question"]), catcher)
    else:
        evidence = retrieve(row["question"], chunks, index, embedder)
        answer, model = ask_llm(prompt_baseline_b(evidence, row["question"]), catcher)
    if answer == "LLM_FAILED":
        return False, "LLM_FAILED", ""
    return True, answer, model


def retry_sentra(row: dict, args, rag: SessionRAGManager, agent: ResearchAgent,
                 llm: TrackedLLM, sessions: dict) -> tuple[bool, str, str, str, str, str]:
    paper = row["paper"]
    if paper not in sessions:
        pdf = Path(pdf_for(paper, args))
        sid = rag.create_session()
        rag.add_documents(sid, [(pdf.name, pdf.read_bytes())])
        sessions[paper] = sid
    sid = sessions[paper]
    llm.reset()
    result = agent.run(session_id=sid, query=row["question"], top_k=args.top_k)
    if not result.sufficient_evidence:
        status = "ABSTAINED_NO_EVIDENCE"
    elif llm.failed:
        return False, "LLM_FAILED", "", "", "", ""
    else:
        status = "LLM_ANSWER"
    pages = ", ".join(str(e.get("page")) for e in result.evidence)
    return True, result.answer, llm.model, pages, status, f"{result.faithfulness_score:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--transformer", default="attention.pdf")
    ap.add_argument("--resnet", default="ML.pdf")
    ap.add_argument("--gcn", default="semisupervised.pdf")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--max-tries", type=int, default=3)
    ap.add_argument("--wait-base", type=float, default=10.0,
                    help="Wait before retry i is wait_base * i seconds (10, 20, 30 ...)")
    ap.add_argument("--limit", type=int, default=0, help="Retry at most N rows (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="Only list the failed rows")
    ap.add_argument("--label", action="store_true", help="Re-run auto-labelling after retry")
    ap.add_argument("--set", dest="set_no", default="1")
    args = ap.parse_args()

    src = Path(args.src)
    with src.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    targets = [i for i, r in enumerate(rows) if is_failed(r)]
    if args.limit:
        targets = targets[:args.limit]
    print(f"{src}: {len(rows)} rows, {len(targets)} LLM_FAILED row(s) selected")
    for i in targets:
        r = rows[i]
        print(f"  {r.get('paper')} Q{r.get('q_no')} {r.get('method', r.get('method', 'SENTRA-AI'))}: "
              f"{r.get('question', '')[:90]}")
    if args.dry_run or not targets:
        print("Dry run / nothing to retry. No API calls made.")
        return

    logging.basicConfig(level=logging.WARNING)
    catcher = ModelNameCatcher()
    logging.getLogger("app.agents.llm_backend").addHandler(catcher)

    for col in ("retry_attempts", "retry_note"):
        if col not in fields:
            fields.append(col)
    for col in fields:
        for r in rows:
            r.setdefault(col, "")

    still_failed = []
    is_sentra = any(r.get("status", "") != "" for r in rows) or any(
        r.get("method", "") == "SENTRA-AI" for r in rows)
    baseline_cache: dict = {}
    sessions: dict = {}
    rag = SessionRAGManager() if is_sentra else None
    llm = TrackedLLM(catcher)
    agent = ResearchAgent(rag, llm_callable=llm) if is_sentra else None

    try:
        for i in targets:
            row = rows[i]
            success = False
            note = ""
            for attempt in range(1, args.max_tries + 1):
                try:
                    if is_sentra:
                        ok, answer, model, pages, status, faith = retry_sentra(
                            row, args, rag, agent, llm, sessions)
                        if ok:
                            row["answer"], row["model_used"] = answer, model
                            row["retrieved_pages"], row["status"] = pages, status
                            row["auto_faithfulness"] = faith
                    else:
                        ok, answer, model = retry_baseline(row, args, catcher, baseline_cache)
                        if ok:
                            row["answer"], row["model_used"] = answer, model
                    if ok:
                        success = True
                        note = f"recovered on try {attempt}"
                        break
                    note = note or "LLM call failed"
                except Exception as exc:
                    note = f"{type(exc).__name__}: {exc}"
                if attempt < args.max_tries:
                    wait = args.wait_base * attempt
                    print(f"  retry {attempt}/{args.max_tries} failed; waiting {wait:.0f}s")
                    time.sleep(wait)
            row["retry_attempts"] = str(attempt)
            row["retry_note"] = note
            if not success:
                row["answer"] = "LLM_FAILED"
                if "status" in row:
                    row["status"] = "LLM_FAILED"
                still_failed.append((row.get("paper"), row.get("q_no"), row.get("method", ""), note))
                print(f"  STILL FAILED: {row.get('paper')} Q{row.get('q_no')} ({note})")
            else:
                print(f"  recovered: {row.get('paper')} Q{row.get('q_no')} ({note})")
    finally:
        if rag is not None:
            for sid in sessions.values():
                rag.delete_session(sid)

    out = Path(args.out)
    if out.resolve() == src.resolve():
        backup = src.with_name(src.stem + "_before_retry.csv")
        shutil.copy2(src, backup)
        print(f"Backup written to {backup}")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")

    if args.label:
        from label_results import label_file
        label_file(out, Path(str(out).replace(".csv", "_autolabelled.csv")), args.set_no)

    print(f"\nStill FAILED: {len(still_failed)} row(s)")
    for item in still_failed:
        print("  ", item)


if __name__ == "__main__":
    main()
