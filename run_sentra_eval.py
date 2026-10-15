"""Run the SENTRA-AI Research Agent on the same 30 evaluation questions.

Put this file in the SENTRA-AI2 repo root (next to main.py and run_baselines.py) and run:

    python run_sentra_eval.py --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf

It uses the real ResearchAgent and SessionRAGManager from the app, one fresh session per
paper, top_k=3, and the same OpenRouter call as the baselines (no offline template).
Results are written to sentra_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.agents import ResearchAgent
from app.agents.llm_backend import call_openrouter
from app.rag import SessionRAGManager

from run_baselines import ANSWERABLE, QUESTIONS, ModelNameCatcher


class TrackedLLM:
    """Wraps the LLM call so we know whether it was called, failed, and which model answered."""
    def __init__(self, catcher: ModelNameCatcher) -> None:
        self.catcher = catcher
        self.reset()

    def reset(self) -> None:
        self.called = False
        self.failed = False
        self.model = ""
        self.catcher.last_model = ""

    def __call__(self, prompt: str) -> str:
        self.called = True
        answer = call_openrouter(prompt)
        self.model = self.catcher.last_model
        if not answer:
            self.failed = True
            raise RuntimeError("LLM call failed")
        return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer", required=True)
    parser.add_argument("--resnet", required=True)
    parser.add_argument("--gcn", required=True)
    parser.add_argument("--out", default="sentra_results.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    catcher = ModelNameCatcher()
    logging.getLogger("app.agents.llm_backend").addHandler(catcher)

    llm = TrackedLLM(catcher)
    rag = SessionRAGManager()
    agent = ResearchAgent(rag, llm_callable=llm)
    papers = {"transformer": args.transformer, "resnet": args.resnet, "gcn": args.gcn}

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["paper", "q_no", "answerable", "question", "method", "answer",
                         "model_used", "retrieved_pages", "status", "auto_faithfulness"])
        for paper, path in papers.items():
            pdf = Path(path)
            print(f"\n=== {paper}: {pdf}")
            session_id = rag.create_session()  # fresh, isolated session per paper
            try:
                ingestion = rag.add_documents(session_id, [(pdf.name, pdf.read_bytes())])
                print(f"  chunks indexed: {ingestion.chunk_count}")

                for number, question in enumerate(QUESTIONS[paper], start=1):
                    llm.reset()
                    result = agent.run(session_id=session_id, query=question, top_k=3)

                    if not result.sufficient_evidence:
                        status = "ABSTAINED_NO_EVIDENCE"   # agent refused, LLM not called
                    elif llm.failed:
                        status = "LLM_FAILED"              # extractive fallback, do not score
                    else:
                        status = "LLM_ANSWER"

                    pages = ", ".join(str(e.get("page")) for e in result.evidence)
                    writer.writerow([paper, number, "yes" if number <= ANSWERABLE else "no",
                                     question, "SENTRA-AI", result.answer, llm.model, pages,
                                     status, f"{result.faithfulness_score:.3f}"])
                    f.flush()
                    print(f"  Q{number}: {status} ({llm.model or '-'})")
                    time.sleep(2)
            finally:
                rag.delete_session(session_id)

    print(f"\nDone. Results saved to {args.out}")


if __name__ == "__main__":
    main()
