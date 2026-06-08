"""Estado del grafo y configuración de sesión (contratos de Fase 1, §4 y §9).

Modela 1:1 la plantilla YAML por juego (§9) en `*Config` Pydantic y el `AgentState`
(`TypedDict` con reductores) que viaja por los nodos de LangGraph (§4). `GameConfig`
es el agregado raíz que devuelve `load_game_config`: contiene el bloque `game`
(inyectado en el *system prompt*) y los bloques `capture`/`llm`/`run` que configuran
captura, fábrica de LLM y grafo.
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import yaml
from pydantic import BaseModel, ConfigDict, Field

from llm.base import AgentDecision


class _Strict(BaseModel):
    """Base con validación estricta: rechaza claves desconocidas en el YAML."""

    model_config = ConfigDict(extra="forbid")


class GameSpec(_Strict):
    """Bloque `game:` de la plantilla — se inyecta en el *system prompt* (§9)."""

    name: str
    description: str
    objective: str
    mechanics: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    win_condition: str
    lose_condition: str


class Region(_Strict):
    """Región fija de captura en píxeles de pantalla `(left, top, width, height)`."""

    left: int
    top: int
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class Grid(_Strict):
    """Rejilla etiquetada NxM, ayuda visual de *grounding* (§3)."""

    cols: int = Field(..., gt=0)
    rows: int = Field(..., gt=0)


class CaptureConfig(_Strict):
    """Bloque `capture:` — región, rejilla e intervalo entre ciclos (§9)."""

    region: Region
    grid: Grid
    interval_s: float = Field(..., gt=0)


class LLMConfig(_Strict):
    """Bloque `llm:` — selecciona el proveedor y sus parámetros (§9).

    `base_url` lo usa `lmstudio`; `api_key` lo usa `gemini` (en la práctica desde
    `.env`, nunca commiteada). Ambos opcionales aquí porque dependen del proveedor.
    """

    provider: Literal["lmstudio", "gemini"]
    model: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = Field(default=0.2, ge=0, le=2)


class RunConfig(_Strict):
    """Bloque `run:` — modo de ejecución y límites del bucle (§9)."""

    mode: Literal["auto", "step"] = "auto"
    max_steps: int = Field(default=300, gt=0)
    stuck_threshold: int = Field(default=4, ge=0)


class GameConfig(_Strict):
    """Configuración completa de una sesión: agregado raíz de la plantilla (§9).

    Es lo que devuelve `load_game_config` y lo que viaja inmutable en `AgentState`.
    El *system prompt* se deriva de `.game`; `.capture`/`.llm`/`.run` configuran las
    capas de I/O, la fábrica de LLM y el grafo respectivamente.
    """

    game: GameSpec
    capture: CaptureConfig
    llm: LLMConfig
    run: RunConfig


class AgentState(TypedDict):
    """Estado que LangGraph hace viajar por los nodos del ciclo (§4).

    `history` y `trace` usan el reductor `operator.add` para acumular dentro del
    *thread* de la sesión (memoria de sesión); el resto se sobrescribe por nodo.
    """

    config: GameConfig
    frame: bytes
    frame_annotated: bytes
    decision: AgentDecision | None
    history: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    step: int
    stuck_count: int
    status: str  # running | paused | done | error


def load_game_config(path: str | Path) -> GameConfig:
    """Carga y valida una plantilla YAML de juego (§9) a un `GameConfig`.

    Validación estricta vía Pydantic: claves desconocidas, tipos incorrectos o
    bloques que falten levantan `ValidationError`.
    """

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return GameConfig.model_validate(raw)
