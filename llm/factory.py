"""Fábrica de `VisionLLM`: selección de proveedor por configuración (Fase 2, §5).

`build_llm` traduce un `LLMConfig` (bloque `llm:` de la plantilla del juego) al
adaptador concreto y lo envuelve en `RetryingVisionLLM`, de modo que cambiar de Gemma
a Gemini es **una línea de configuración**. El resto del sistema recibe siempre un
`VisionLLM` opaco; no conoce qué proveedor hay detrás ni el retry.
"""

from __future__ import annotations

from agent.state import LLMConfig
from llm.base import VisionLLM
from llm.gemini import GeminiVisionLLM
from llm.lmstudio import LMStudioVisionLLM
from llm.retry import RetryingVisionLLM

#: Reintentos por defecto del wrapper de retry. No vive en `LLMConfig` porque los
#: contratos de Fase 1 están congelados; es un detalle de la fábrica, no del esquema.
DEFAULT_RETRY_ATTEMPTS = 3


def build_llm(cfg: LLMConfig) -> VisionLLM:
    """Construye el `VisionLLM` del proveedor de `cfg`, con retry/re-prompt encima."""

    match cfg.provider:
        case "lmstudio":
            inner: VisionLLM = LMStudioVisionLLM(
                cfg.base_url, cfg.model, temperature=cfg.temperature
            )
        case "gemini":
            inner = GeminiVisionLLM(cfg.model, cfg.api_key, temperature=cfg.temperature)
        case _:
            raise ValueError(f"Proveedor no soportado: {cfg.provider}")

    return RetryingVisionLLM(inner, attempts=DEFAULT_RETRY_ATTEMPTS)
