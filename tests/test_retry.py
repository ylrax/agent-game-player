"""Tests del wrapper común `RetryingVisionLLM` (Fase 2).

Usa un `VisionLLM` falso que falla con `ValidationError` un número fijo de veces y
registra los `context` recibidos, para verificar: (a) que reintenta y acaba devolviendo
una decisión válida, (b) que el re-prompt del reintento incluye el error de validación,
y (c) que se rinde re-lanzando tras agotar los intentos.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm.base import AgentDecision
from llm.retry import RetryingVisionLLM

VALID_DECISION = {
    "observation": "ok",
    "reasoning": "ok",
    "action": {"type": "wait"},
    "confidence": 0.5,
    "done": False,
}


class FlakyLLM:
    """`VisionLLM` falso: falla las primeras `fail_times` llamadas, luego acierta."""

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls = 0
        self.contexts: list[str] = []

    def decide(self, *, image_png, system_prompt, context) -> AgentDecision:
        self.calls += 1
        self.contexts.append(context)
        if self.calls <= self.fail_times:
            AgentDecision.model_validate({})  # provoca ValidationError
        return AgentDecision.model_validate(VALID_DECISION)


def test_retries_then_succeeds_and_reprompts_with_error() -> None:
    inner = FlakyLLM(fail_times=1)
    wrapped = RetryingVisionLLM(inner, attempts=3)

    out = wrapped.decide(image_png=b"x", system_prompt="s", context="contexto-base")

    assert isinstance(out, AgentDecision)
    assert inner.calls == 2
    # El primer intento usa el context tal cual.
    assert inner.contexts[0] == "contexto-base"
    # El reintento re-prompta incluyendo el error de validación.
    assert inner.contexts[1].startswith("contexto-base")
    assert "[CORRECCION]" in inner.contexts[1]
    assert "AgentDecision" in inner.contexts[1] or "validation" in inner.contexts[1].lower()


def test_gives_up_after_attempts() -> None:
    inner = FlakyLLM(fail_times=99)
    wrapped = RetryingVisionLLM(inner, attempts=3)

    with pytest.raises(ValidationError):
        wrapped.decide(image_png=b"x", system_prompt="s", context="c")
    assert inner.calls == 3


def test_no_retry_on_first_success() -> None:
    inner = FlakyLLM(fail_times=0)
    wrapped = RetryingVisionLLM(inner, attempts=3)

    wrapped.decide(image_png=b"x", system_prompt="s", context="c")
    assert inner.calls == 1


def test_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError):
        RetryingVisionLLM(FlakyLLM(0), attempts=0)
