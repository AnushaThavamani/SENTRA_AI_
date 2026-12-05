"""Small deterministic DomainGuardrail tests using stubbed research results."""
from __future__ import annotations

import csv
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.guardrails.domain_guardrail import DomainGuardrail
from app.guardrails.models import ImplementationSupport, PaperRelevance


OUT = Path(__file__).with_name("domain_gateway_cases.csv")


class StubResearchAgent:
    def __init__(self, results=None, error=None):
        self.results = list(results or [])
        self.error = error
        self.queries: list[str] = []

    def run(self, *, session_id: str, query: str):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        if not self.results:
            raise AssertionError("Unexpected additional research-agent call")
        return self.results.pop(0)


def result(sufficient: bool):
    return SimpleNamespace(sufficient_evidence=sufficient)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    cases = []

    casespecs = [
        ("DG-POS-01", "positive", [result(True), result(True)],
         None, PaperRelevance.SUPPORTED, ImplementationSupport.APPLICABLE),
        ("DG-NEG-01", "negative", [result(False), result(False)],
         None, PaperRelevance.UNSUPPORTED, ImplementationSupport.IMPLEMENTATION_UNSUPPORTED),
        ("DG-NEG-02", "negative", [result(True), result(False)],
         None, PaperRelevance.SUPPORTED, ImplementationSupport.IMPLEMENTATION_UNSUPPORTED),
        ("DG-FAIL-01", "failure", [], ConnectionError("simulated retriever outage"),
         None, None),
    ]

    for case_id, category, results, error, expected_relevance, expected_support in casespecs:
        stub = StubResearchAgent(results, error)
        gateway = DomainGuardrail(stub)
        expected = (
            f"{expected_relevance.value}/{expected_support.value}"
            if expected_relevance is not None else "ConnectionError propagated"
        )
        try:
            relevance, support, message = gateway.validate("stub-session", "implement a paper method")
            observed = f"{relevance.value}/{support.value}"
            passed = expected_relevance is not None and (relevance, support) == (
                expected_relevance, expected_support
            )
            error_text = ""
        except Exception as exc:
            observed = f"{type(exc).__name__} propagated"
            passed = expected_relevance is None and isinstance(exc, ConnectionError)
            error_text = f"{type(exc).__name__}: {exc}"
            message = ""
        cases.append({
            "case_id": case_id,
            "category": category,
            "expected": expected,
            "observed": observed,
            "passed": int(passed),
            "research_calls": len(stub.queries),
            "failure_behavior": error_text,
            "evidence_note": "Deterministic stubbed downstream ResearchAgent; not an end-to-end corpus evaluation.",
        })

    with OUT.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    print(f"cases={len(cases)} passed={sum(c['passed'] for c in cases)} output={OUT}")


if __name__ == "__main__":
    main()
