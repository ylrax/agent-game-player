"""Contratos núcleo del LLM: esquema de salida común e interfaz `VisionLLM`.

Estos son los contratos congelados de la Fase 1 (§5 del spec). Todo el sistema
—grafo, ejecutor y traza— conoce *solo* este esquema, de modo que los adaptadores
de LM Studio y Gemini son intercambiables. Las coordenadas son **normalizadas
[0,1]** dentro del fragmento capturado; el mapeo a píxeles vive únicamente en
`ActionExecutor` (regla dura de CLAUDE.md).
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    """Tipos de acción que el agente puede ejecutar sobre el juego (§5)."""

    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    DRAG = "drag"
    KEY = "key"
    HOTKEY = "hotkey"
    WAIT = "wait"
    DONE = "done"


class Action(BaseModel):
    """Acción estructurada en coordenadas normalizadas `[0,1]` (§3, §5).

    El modelo nunca devuelve píxeles absolutos: `x`/`y` (y `x2`/`y2` para drag)
    son fracciones del fragmento capturado. `keys` cubre `key`/`hotkey`.
    """

    type: ActionType
    x: float | None = Field(default=None, ge=0, le=1)
    y: float | None = Field(default=None, ge=0, le=1)
    x2: float | None = Field(default=None, ge=0, le=1)
    y2: float | None = Field(default=None, ge=0, le=1)
    keys: list[str] | None = None


class AgentDecision(BaseModel):
    """Salida estructurada de una llamada al `VisionLLM` (§5).

    Lleva la tripleta de trazabilidad —qué percibió / qué razonó / qué acción—
    en una sola respuesta, por lo que la `TraceEntry` sale casi gratis (§8).
    """

    observation: str = Field(..., description="Estado del juego visible en pantalla")
    reasoning: str = Field(..., description="Por que se elige esta accion")
    action: Action
    confidence: float = Field(..., ge=0, le=1)
    done: bool = False


@runtime_checkable
class VisionLLM(Protocol):
    """Interfaz única de acceso al LLM multimodal (regla dura de CLAUDE.md).

    Cualquier adaptador (LM Studio, Gemini) o doble de test la implementa. El
    resto del sistema no conoce ningún SDK; solo este `Protocol` y `AgentDecision`.
    """

    def decide(
        self, *, image_png: bytes, system_prompt: str, context: str
    ) -> AgentDecision: ...
