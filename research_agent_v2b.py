"""ResearchAgentV2: fewer wrong refusals, still no hallucinated answers.

Drop-in replacement for app.agents.research_agent.ResearchAgent (same run() signature and
ResearchResult). Put this file in the repo root (next to main.py). Nothing in app/ is edited.

What changes compared with the original agent
1. Corrective retrieval. If the first pass says the evidence is insufficient, the LLM writes 3
   alternative search queries in the paper's own vocabulary (symbols, abbreviations, section
   names). The agent retrieves again with those queries, merges the chunks and asks once more.
   Questions the paper cannot answer still end in a refusal.
2. Verified answers. The LLM must return its answer together with verbatim quotes from the
   evidence. The agent refuses to return an answer unless
     - every quote is found in the retrieved text (checked in code, not by the LLM), and
     - every number in the answer appears inside the quotes.
   An answer built from the model's own memory of the paper fails this check and becomes a
   refusal, which is what stops hallucination on unanswerable questions.
3. Partial answers are allowed: if only part of a question is covered, the agent answers that
   part and says what is missing.
"""
from __future__ import annotations

import json
import logging
import re

from app.agents.research_agent import ResearchAgent, ResearchResult

logger = logging.getLogger(__name__)

REFUSAL = "The uploaded documents do not provide sufficient evidence to answer this question."

_SYSTEM = (
    "You are a careful research assistant. Answer ONLY from the numbered evidence passages. "
    "Never use outside knowledge, even if you recognise the paper. "
    "Return a single JSON object and nothing else, with these keys:\n"
    '  "verdict": "ANSWER" or "INSUFFICIENT"\n'
    '  "answer": short direct answer (empty if INSUFFICIENT). If the passages only cover part of '
    "the question, answer that part and say what is not stated.\n"
    '  "quotes": list of 1-3 VERBATIM spans copied exactly from the passages that contain the '
    "values you state (empty if INSUFFICIENT).\n"
    "Use INSUFFICIENT whenever the passages do not explicitly state what is asked. "
    "Do not infer, estimate, or say what is 'typical'."
)

_EXPAND = (
    "A search over a research paper failed to find the passage that answers this question.\n"
    "Question: {q}\n"
    "Write 3 short alternative search queries (one per line, no numbering) that use the wording "
    "the paper itself would use: symbols (d_model, d_ff, beta), abbreviations, section or table "
    "names, and synonyms (e.g. 'optimizer' -> 'Adam', 'inner dimension' -> 'inner-layer "
    "dimensionality', 'hidden units' -> 'hidden layer size'). Do NOT answer the question."
)


def _norm(text: str) -> str:
    text = text.lower()
    for a, b in (("\u2212", "-"), ("\u2013", "-"), ("\u2014", "-"), ("\u00b7", " "), ("\u00d7", "x")):
        text = text.replace(a, b)
    text = re.sub(r"-\s*\n\s*", "", text)          # hyphenation across line breaks
    text = re.sub(r"[\\${}_^]", " ", text)           # LaTeX markup
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", _norm(text))


def _numbers(text: str) -> set[str]:
    t = _norm(text).replace(",", "")
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def _quote_in_evidence(quote: str, evidence_text: str, threshold: float = 0.85) -> bool:
    q = _tokens(quote)
    ev = _tokens(evidence_text)
    if len(q) < 2 or not ev:
        return False
    qset = set(q)
    w = len(q)
    best = 0.0
    for start in range(0, max(1, len(ev) - w + 1), max(1, w // 8)):
        window = set(ev[start:start + w + 4])
        best = max(best, len(qset & window) / len(qset))
        if best >= threshold:
            return True
    return best >= threshold


def _parse_json(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class ResearchAgentV2(ResearchAgent):
    def __init__(self, rag_manager, llm_callable, top_k_expand: int = 8, max_chunks: int = 14,
                 strict_numbers: bool = True) -> None:
        super().__init__(rag_manager, llm_callable)
        self._top_k_expand = top_k_expand
        self._max_chunks = max_chunks
        self._strict_numbers = strict_numbers

    # ------------------------------------------------------------------
    def run(self, *, session_id: str, query: str, top_k: int = 5) -> ResearchResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        evidence = self._rag_manager.retrieve(session_id, query, top_k)
        if not evidence:
            return self._refuse(session_id, query)

        try:
            verdict = self._ask(query, evidence)
            if verdict is None:  # insufficient or failed verification -> corrective retrieval
                extra = self._expanded_retrieval(session_id, query)
                merged = self._merge(evidence, extra)
                if len(merged) > len(evidence):
                    evidence = merged
                    verdict = self._ask(query, evidence)
        except Exception as exc:  # LLM failure: surface it, the eval script records LLM_FAILED
            logger.warning("LLM call failed in V2 agent: %s", exc)
            return ResearchResult(session_id, query, "LLM_CALL_FAILED", evidence, True, 1.0)

        if verdict is None:
            return self._refuse(session_id, query)

        answer, used = verdict
        faith = self._compute_faithfulness(answer, used)
        return ResearchResult(session_id, query, answer, used, True, faith)

    # ------------------------------------------------------------------
    def _ask(self, query: str, evidence: list[dict]) -> tuple[str, list[dict]] | None:
        context = self._build_context_block(evidence)
        prompt = f"{_SYSTEM}\n\n### EVIDENCE\n{context}\n\n### QUESTION\n{query}\n\nJSON:"
        raw = self._llm(prompt)
        data = _parse_json(raw or "")
        if data is None:
            logger.info("V2: unparseable LLM output, treated as insufficient")
            return None
        if str(data.get("verdict", "")).upper() != "ANSWER":
            return None
        answer = str(data.get("answer", "")).strip()
        quotes = [str(q) for q in (data.get("quotes") or []) if str(q).strip()]
        if not answer or not quotes:
            return None

        corpus = " ".join(str(e.get("text", "")) for e in evidence)
        if not all(_quote_in_evidence(q, corpus) for q in quotes):
            logger.info("V2: quote not found in evidence -> rejected")
            return None
        if self._strict_numbers:
            quote_nums = _numbers(" ".join(quotes))
            if not _numbers(answer) <= quote_nums:
                logger.info("V2: answer contains numbers not present in quotes -> rejected")
                return None
        return answer, evidence

    def _expanded_retrieval(self, session_id: str, query: str) -> list[dict]:
        raw = self._llm(_EXPAND.format(q=query)) or ""
        queries = [ln.strip(" -*\t") for ln in raw.splitlines() if ln.strip()][:3]
        out: list[dict] = []
        for q in queries:
            out.extend(self._rag_manager.retrieve(session_id, q, self._top_k_expand))
        return out

    def _merge(self, first: list[dict], extra: list[dict]) -> list[dict]:
        seen, merged = set(), []
        for item in first + extra:
            key = (item.get("source"), item.get("page"), str(item.get("text", ""))[:80])
            if key not in seen:
                seen.add(key)
                merged.append(item)
        return merged[: self._max_chunks]

    @staticmethod
    def _refuse(session_id: str, query: str) -> ResearchResult:
        return ResearchResult(session_id, query, REFUSAL, [], False, 1.0)
