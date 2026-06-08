"""Capa de retry/re-prompt común para cualquier `VisionLLM` (Fase 2).

Mitigación de la nota de §5 del spec: un modelo local débil (Gemma 12B) cumple peor
los esquemas JSON estrictos y `model_validate_json` puede fallar. En vez de duplicar
la lógica de reintento en cada adaptador, `RetryingVisionLLM` envuelve *cualquier*
`VisionLLM` y reintenta hasta `attempts` veces. En cada reintento **re-prompta
incluyendo el error de validación anterior** en el `context`, lo que mejora de forma
notable el cumplimiento del esquema en modelos débiles. Si se agotan los intentos,
re-lanza la última `ValidationError` (el bucle del agente la trata como ciclo fallido).
"""

from __future__ import annotations

from pydantic import ValidationError

from llm.base import AgentDecision, VisionLLM


def _augment(context: str, error: ValidationError) -> str:
    """Añade al `context` el error del intento previo para guiar la corrección."""

    return (
        f"{context}\n\n"
        "[CORRECCION] Tu respuesta anterior no era un AgentDecision valido. "
        "Estos son los errores de validacion:\n"
        f"{error}\n"
        "Devuelve EXCLUSIVAMENTE un JSON valido que cumpla el esquema, sin texto extra."
    )


class RetryingVisionLLM:
    """Envuelve un `VisionLLM` y reintenta con re-prompt ante JSON inválido."""

    def __init__(self, inner: VisionLLM, *, attempts: int = 3) -> None:
        if attempts < 1:
            raise ValueError("attempts debe ser >= 1")
        self.inner = inner
        self.attempts = attempts

    def decide(
        self, *, image_png: bytes, system_prompt: str, context: str
    ) -> AgentDecision:
        last_error: ValidationError | None = None
        for _ in range(self.attempts):
            attempt_context = (
                context if last_error is None else _augment(context, last_error)
            )
            try:
                return self.inner.decide(
                    image_png=image_png,
                    system_prompt=system_prompt,
                    context=attempt_context,
                )
            except ValidationError as exc:
                last_error = exc
        assert last_error is not None  # garantizado: attempts >= 1
        raise last_error
