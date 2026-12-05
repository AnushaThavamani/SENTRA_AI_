"""Run Baseline A (full paper) and Baseline B (plain RAG) on the evaluation questions.

Put this file in the SENTRA-AI2 repo root (next to main.py) and run:

    python run_baselines.py --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf
    python run_baselines.py --set 2 --out baseline_results_set2.csv --transformer attention.pdf --resnet ML.pdf --gcn semisupervised.pdf

It uses the same LLM call, system prompt, temperature, chunking, embeddings and
top-3 FAISS retrieval as SENTRA-AI, so the only differences are the ones being tested.
Results are written to baseline_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import logging
import time

import faiss
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from llm_provider import call_llm as call_openrouter  # provider-agnostic; see llm_provider.py
from app.rag.chunker import PageChunker
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.pdf_processor import PDFProcessor

TOP_K = 3  # same as the SENTRA-AI Research Agent

# Set 1: the original 30 questions, exactly as used for SENTRA-AI. Do not reword them.
QUESTIONS = {
    "transformer": [
        "How many layers are in the encoder?",
        "What is the model dimension d_model?",
        "How many attention heads are used?",
        "What is the inner dimension of the feed-forward network?",
        "Which optimizer was used, and with what settings?",
        "How many warmup steps were used in the learning rate schedule?",
        "Why are the dot products scaled by 1/√d_k?",
        "What weight decay value was used during training?",
        "What random seed was used for the experiments?",
        "What accuracy did the Transformer achieve on ImageNet?",
    ],
    "resnet": [
        "What function does a residual block learn?",
        "Which optimizer and mini-batch size were used for ImageNet?",
        "What was the starting learning rate, and how was it changed?",
        "What values were used for weight decay and momentum?",
        "Was dropout used?",
        "What layers make up the bottleneck block?",
        "What top-5 error did the ensemble achieve on the ImageNet test set?",
        "How many attention heads does ResNet use?",
        "What label smoothing value was used?",
        "What random seed was used for the experiments?",
    ],
    "gcn": [
        "What is the layer-wise propagation rule of the GCN?",
        "How many layers does the GCN used in the experiments have?",
        "How many hidden units were used for the citation datasets?",
        "What dropout rate and L2 regularization were used for the citation datasets?",
        "Which optimizer and learning rate were used?",
        "Which datasets were used in the experiments?",
        "What classification accuracy did the GCN achieve on Cora?",
        "How many attention heads were used?",
        "What learning rate warmup schedule was used?",
        "What BLEU score did the model achieve on WMT 2014 English–German translation?",
    ],
}
ANSWERABLE = 7  # first 7 questions per paper are answerable, last 3 are not

# Set 2: 30 new questions (7 answerable + 3 unanswerable per paper), checked against the three PDFs.
QUESTIONS_SET2 = {
    "transformer": [
        "How many identical layers are in the encoder stack?",
        "What is the output dimension d_model of all sub-layers?",
        "How many attention heads are used, and what is d_k per head?",
        "What is the inner-layer dimension of the feed-forward network?",
        "What are the Adam values beta1, beta2 and epsilon?",
        "How many warmup steps are used in the learning rate schedule?",
        "What beam size and length penalty are used at inference?",
        "What random seed was used for training?",
        "What BLEU score did the model get on English-to-Russian translation?",
        "What gradient clipping threshold was used?",
    ],
    "resnet": [
        "What weight decay and momentum were used for ImageNet training?",
        "What mini-batch size and starting learning rate were used on ImageNet?",
        "What top-5 error did the ensemble get on the ImageNet test set?",
        "How many FLOPs does the 34-layer network have?",
        "On ImageNet, what is the top-1 error of the 34-layer plain net and the 34-layer ResNet?",
        "What test error did ResNet-110 get on CIFAR-10?",
        "What are the three layers in the bottleneck block?",
        "What accuracy did ResNet get on CIFAR-100?",
        "What was the inference time of ResNet-152 in milliseconds?",
        "How many days did it take to train ResNet-152?",
    ],
    "gcn": [
        "What dropout rate is used for Citeseer, Cora and Pubmed?",
        "How many labels per class are used for training on citation networks?",
        "How many test examples and validation examples are used?",
        "What accuracy does GCN get on Cora?",
        "What is the maximum number of epochs, and the early stopping window?",
        "How many nodes does the Cora dataset have?",
        "How many hidden units are used for NELL?",
        "What accuracy does GCN get on the Reddit dataset?",
        "How many GB of GPU memory does Pubmed training use?",
        "What random seed was used for the dataset splits?",
    ],
}


def get_questions(set_no: int = 1):
    return QUESTIONS if set_no == 1 else QUESTIONS_SET2


class ModelNameCatcher(logging.Handler):
    """Records which OpenRouter model answered, from the backend's own log line."""
    def __init__(self) -> None:
        super().__init__()
        self.last_model = ""

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "OpenRouter model used" in message or "LLM model used" in message:
            self.last_model = message.split(":", 1)[-1].strip()


def ask_llm(prompt: str, catcher: ModelNameCatcher) -> tuple[str, str]:
    """Call the LLM with no offline fallback. A failure is recorded, never replaced."""
    catcher.last_model = ""
    answer = call_openrouter(prompt)
    if not answer:
        return "LLM_FAILED", ""
    return answer.strip(), catcher.last_model


def load_paper(path: str):
    report = PDFProcessor().extract_files([path])
    if not report.has_text:
        raise SystemExit(f"Could not read {path}: {report.problems}")
    full_text = "\n\n".join(f"[Page {p.page}]\n{p.text}" for p in report.pages)
    chunks = PageChunker(500, 50).chunk_pages(report.pages)
    return full_text, chunks


def build_index(chunks, embedder):
    vectors = np.asarray(embedder.encode([c.text for c in chunks]), dtype=np.float32)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(question, chunks, index, embedder):
    query = np.asarray(embedder.encode([question]), dtype=np.float32)
    _, ids = index.search(query, TOP_K)
    return [chunks[i] for i in ids[0] if i >= 0]


def prompt_baseline_a(full_text: str, question: str) -> str:
    return f"Here is a research paper.\n\n{full_text}\n\nQuestion: {question}\nAnswer:"


def prompt_baseline_b(evidence, question: str) -> str:
    context = "\n\n".join(c.text for c in evidence)
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer", required=True, help="Path to Attention Is All You Need PDF")
    parser.add_argument("--resnet", required=True, help="Path to Deep Residual Learning PDF")
    parser.add_argument("--gcn", required=True, help="Path to the GCN PDF")
    parser.add_argument("--out", default="baseline_results.csv")
    parser.add_argument("--set", type=int, default=1, choices=[1, 2],
                        help="Question set: 1 = original 30, 2 = new 30")
    args = parser.parse_args()
    questions = get_questions(args.set)

    logging.basicConfig(level=logging.WARNING)
    catcher = ModelNameCatcher()
    logging.getLogger("app.agents.llm_backend").addHandler(catcher)

    embedder = SentenceTransformerEmbedder()
    papers = {"transformer": args.transformer, "resnet": args.resnet, "gcn": args.gcn}

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["paper", "q_no", "answerable", "question", "method",
                         "answer", "model_used", "retrieved_pages"])
        for paper, path in papers.items():
            print(f"\n=== {paper}: {path}")
            full_text, chunks = load_paper(path)
            index = build_index(chunks, embedder)

            for number, question in enumerate(questions[paper], start=1):
                answerable = "yes" if number <= ANSWERABLE else "no"

                answer, model = ask_llm(prompt_baseline_a(full_text, question), catcher)
                writer.writerow([paper, number, answerable, question, "Baseline A", answer, model, "full paper"])
                print(f"  Q{number} Baseline A: {'FAILED' if answer == 'LLM_FAILED' else 'ok'} ({model})")

                evidence = retrieve(question, chunks, index, embedder)
                pages = ", ".join(str(c.page) for c in evidence)
                answer, model = ask_llm(prompt_baseline_b(evidence, question), catcher)
                writer.writerow([paper, number, answerable, question, "Baseline B", answer, model, pages])
                print(f"  Q{number} Baseline B: {'FAILED' if answer == 'LLM_FAILED' else 'ok'} ({model})")

                f.flush()
                time.sleep(2)  # gentle on free-tier rate limits

    print(f"\nDone. Results saved to {args.out}")


if __name__ == "__main__":
    main()