"""Verify CodeAgent deny and LLM-failure paths with deterministic inputs."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.agents.code_agent import CodeAgent, CodeGenerationError
from app.guardrails.models import AIParadigm, GuardrailResult, GuardrailTerminalState

OUT = Path(__file__).with_name("code_agent_failure_cases.csv")


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    rows = []

    denied = GuardrailResult(
        terminal_state=GuardrailTerminalState.UNRESOLVED,
        attempt_count=3,
        code_generation_allowed=False,
    )
    try:
        CodeAgent._assert_allowed(denied)
        observed, passed = "generation allowed unexpectedly", 0
    except CodeGenerationError as exc:
        observed, passed = f"blocked with {type(exc).__name__}", 1
    rows.append({
        "case_id": "CA-NEG-01",
        "category": "negative",
        "expected": "CodeGenerationError before generation",
        "observed": observed,
        "passed": passed,
        "evidence_note": "Direct CodeAgent policy guard check; no LLM call.",
    })

    def failing_llm(prompt: str) -> str:
        raise ConnectionError("simulated LLM outage")

    allowed = GuardrailResult(
        terminal_state=GuardrailTerminalState.PASS,
        attempt_count=1,
        code_generation_allowed=True,
        detected_paradigm=AIParadigm.DEEP_LEARNING,
        task_description="Implement supported method",
    )
    result = CodeAgent(llm_fn=failing_llm).generate_implementation(allowed)
    passed = not result.success and "LLM call failed" in (result.error_reason or "")
    rows.append({
        "case_id": "CA-FAIL-01",
        "category": "failure",
        "expected": "CodeGenResult.success=False with explicit LLM failure reason",
        "observed": f"success={result.success}; error={result.error_reason}",
        "passed": int(passed),
        "evidence_note": "Injected ConnectionError; no external LLM call.",
    })

    with OUT.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"cases={len(rows)} passed={sum(r['passed'] for r in rows)} output={OUT}")


if __name__ == "__main__":
    main()
