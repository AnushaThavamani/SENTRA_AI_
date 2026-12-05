"""Provider adapter for the evaluation scripts (repo root).

Why this file exists
--------------------
The evaluation runners (``run_baselines.py``, ``run_sentra_eval.py``,
``run_pipeline_eval.py``, ``retry_failed.py``) originally imported
``call_openrouter`` from ``app.agents.llm_backend``.  ``app/`` must not be
edited, and the configured credential has moved from OpenRouter to Google
Gemini (``GEMINI_API_KEY`` / ``GEMINI_MODEL`` in ``.env``).  This module adds a
Gemini transport at the *edge* of the project, leaving all application code
untouched.

Selection rule
--------------
1. If ``OPENROUTER_API_KEY`` is set, delegate to the original
   ``app.agents.llm_backend.call_openrouter`` exactly as before.
2. Otherwise, if ``GEMINI_API_KEY`` is set, call the Google Generative
   Language API.
3. Otherwise return ``None`` (the runners record ``LLM_FAILED``; there is no
   silent offline substitution).

The model that answered is logged as ``LLM model used: <model>`` on the
``app.agents.llm_backend`` logger so the existing ``ModelNameCatcher`` in
``run_baselines.py`` records it in the ``model_used`` column without changes.
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request

logger = logging.getLogger("app.agents.llm_backend")

_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _system_prompt() -> str:
    try:
        from app.agents.llm_backend import _SYSTEM_PROMPT
        return _SYSTEM_PROMPT
    except Exception:
        return (
            "You are an expert ML engineer. You write clean, complete, runnable "
            "Python code that faithfully implements machine learning papers based "
            "on extracted specifications."
        )


def _generation_params() -> tuple[float, float, int]:
    """Mirror the parameters the OpenRouter path uses."""
    try:
        from app.agents.llm_backend import _MAX_NEW_TOKENS, _TEMPERATURE, _TOP_P
        return _TEMPERATURE, _TOP_P, min(_MAX_NEW_TOKENS, 4096)
    except Exception:
        return 0.15, 0.9, 4096


def call_gemini(prompt: str) -> str | None:
    """One Gemini generateContent call. Returns None on any failure."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return None
    model = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
    temperature, top_p, max_tokens = _generation_params()

    payload = json.dumps({
        "systemInstruction": {"parts": [{"text": _system_prompt()}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "topP": top_p,
            "maxOutputTokens": max_tokens,
        },
    }).encode("utf-8")

    url = _GEMINI_ENDPOINT.format(model=model)
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers)
            start = time.time()
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            if "error" in data:
                logger.warning("Gemini %s error: %s", model, str(data["error"])[:200])
                return None

            candidates = data.get("candidates") or []
            if not candidates:
                logger.warning("Gemini %s returned no candidates (promptFeedback=%s)",
                               model, str(data.get("promptFeedback"))[:160])
                return None

            candidate = candidates[0]
            parts = (candidate.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts).strip()
            if not text:
                logger.warning("Gemini %s returned empty text (finishReason=%s)",
                               model, candidate.get("finishReason"))
                return None

            logger.warning("LLM model used: %s", model)
            logger.info("Gemini answered in %.1fs (%d chars, finish=%s)",
                        time.time() - start, len(text), candidate.get("finishReason"))
            return text

        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            logger.warning("Gemini %s -> HTTP %d: %s", model, exc.code, body)
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep([5, 15, 30][attempt])
                continue
            return None
        except Exception as exc:  # network/timeout/SSL
            logger.warning("Gemini %s failed: %s: %s", model, type(exc).__name__, str(exc)[:160])
            if attempt < 3:
                time.sleep([5, 15, 30][attempt])
                continue
            return None

    return None


def call_llm(prompt: str) -> str | None:
    """Single entry point used by every runner script."""
    if (os.getenv("OPENROUTER_API_KEY") or "").strip():
        from app.agents.llm_backend import call_openrouter
        return call_openrouter(prompt)
    if (os.getenv("GEMINI_API_KEY") or "").strip():
        return call_gemini(prompt)
    logger.warning("No LLM credential configured (OPENROUTER_API_KEY / GEMINI_API_KEY)")
    return None


def current_model_name() -> str:
    """Name of the model that will answer next, for progress logs."""
    if (os.getenv("OPENROUTER_API_KEY") or "").strip():
        return (os.getenv("OPENROUTER_MODELS") or os.getenv("OPENROUTER_MODEL")
                or "openrouter/free").split(",")[0].strip()
    return (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()


def backend_name() -> str:
    if (os.getenv("OPENROUTER_API_KEY") or "").strip():
        return "openrouter"
    if (os.getenv("GEMINI_API_KEY") or "").strip():
        return "gemini"
    return "none"
