"""Run the SENTRA-AI Research Agent on the evaluation questions.

Put this file in the SENTRA-AI2 repo root (next to main.py and run_baselines.py) and run:

    python run_sentra_eval.py --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
    python run_sentra_eval.py --set 2 --out sentra_results_set2.csv --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
    python run_sentra_eval.py --top-k 5 --out sentra_results_topk5.csv ...      # retrieval-fix experiment

It uses the real ResearchAgent and SessionRAGManager from the app, one fresh session per
paper, top_k=3 by default, and the same OpenRouter call as the baselines (no offline template).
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
try:
    from research_agent_v2 import ResearchAgentV2
except Exception:
    ResearchAgentV2 = None
try:
    from research_agent_v2b import ResearchAgentV2 as ResearchAgentV2b
except Exception:
    ResearchAgentV2b = None
from llm_provider import call_llm as call_openrouter  # provider-agnostic; see llm_provider.py
from app.rag import SessionRAGManager

from run_baselines import ANSWERABLE, ModelNameCatcher, get_questions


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
    parser.add_argument("--set", type=int, default=1, choices=[1, 2],
                        help="Question set: 1 = original 30, 2 = new 30")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Chunks retrieved per question (retrieval-fix experiment: try 5)")
    parser.add_argument("--agent", choices=["v1", "v2", "v2b"], default="v1",
                        help="Research agent version: v1 (original) or v2 (research_agent_v2.py)")
    parser.add_argument("--strict-numbers", choices=["1", "0"], default="1",
                        help="For v2 only: enforce number verification (1=yes,0=no)")
    args = parser.parse_args()
    questions = get_questions(args.set)

    logging.basicConfig(level=logging.WARNING)
    catcher = ModelNameCatcher()
    logging.getLogger("app.agents.llm_backend").addHandler(catcher)

    llm = TrackedLLM(catcher)
    rag = SessionRAGManager()
    if args.agent == "v2":
        if ResearchAgentV2 is None:
            raise SystemExit("research_agent_v2.py could not be imported")
        agent = ResearchAgentV2(rag, llm_callable=llm,
                                strict_numbers=(args.strict_numbers == "1"))
    elif args.agent == "v2b":
        if ResearchAgentV2b is None:
            raise SystemExit("research_agent_v2b.py could not be imported")
        agent = ResearchAgentV2b(rag, llm_callable=llm,
                                strict_numbers=(args.strict_numbers == "1"))
    else:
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

                for number, question in enumerate(questions[paper], start=1):
                    llm.reset()
                    result = agent.run(session_id=session_id, query=question, top_k=args.top_k)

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