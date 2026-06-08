"""Construcción del *system prompt* y del *context* del ciclo cognitivo (Fase 5, §5/§7).

Dos responsabilidades, ninguna toca el LLM directamente (eso es del adaptador):

- `build_system_prompt(game)` deriva las instrucciones permanentes del bloque `game:`
  de la plantilla (§9): qué juego es, su objetivo y reglas, el contrato de coordenadas
  **normalizadas [0,1]** (§3) y el catálogo de acciones (`ActionType`, §5). Es lo que
  ancla al modelo turno a turno.
- `build_context(history)` resume la **memoria de sesión** (§7): las últimas acciones y
  observaciones, para que el agente no caiga en bucles ni repita acciones fallidas.

Las variantes `*_recovery` son el *prompt* del nodo `recover` (§1): una reflexión que
solo se invoca al detectar atasco y empuja al modelo a probar algo distinto.

Texto puro: este módulo no conoce ningún SDK ni el `Protocol VisionLLM`; solo produce
las cadenas `system_prompt`/`context` que el nodo `reason` pasa a `VisionLLM.decide`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agent.state import GameSpec
from llm.base import Action, ActionType

#: Cuántas entradas recientes de `history` se inyectan en el `context`. La memoria de
#: sesión es un resumen acotado: lo viejo deja de ser relevante y alarga el prompt.
_CONTEXT_WINDOW = 6

#: Catálogo de acciones para el *system prompt*. Espejo de `ActionType` (§5) en lenguaje
#: que el modelo entiende; el esquema estricto lo fuerza el adaptador, esto solo guía.
_ACTION_CATALOG = (
    "- click / double_click / right_click: requieren x,y (centro del objetivo).\n"
    "- drag: requiere x,y (origen) y x2,y2 (destino).\n"
    "- key: una tecla en keys, p. ej. {\"keys\": [\"left\"]}.\n"
    "- hotkey: combinacion en keys, p. ej. {\"keys\": [\"ctrl\", \"z\"]}.\n"
    "- wait: no actua; re-observa la pantalla el siguiente ciclo.\n"
    "- done: marca la partida como terminada (pon tambien done=true)."
)

#: Recordatorio del contrato de coordenadas (§3). El modelo NUNCA da píxeles: solo
#: fracciones del fragmento capturado; la rejilla anotada es la ayuda visual.
_COORD_CONTRACT = (
    "Las coordenadas son SIEMPRE normalizadas en [0,1] dentro del fragmento capturado: "
    "0,0 es la esquina superior-izquierda y 1,1 la inferior-derecha. NUNCA devuelvas "
    "pixeles absolutos. La rejilla roja superpuesta etiqueta el centro de cada celda con "
    "sus coordenadas normalizadas: usala como referencia para estimar x,y."
)


def build_system_prompt(game: GameSpec) -> str:
    """Compone el *system prompt* permanente desde el bloque `game:` de la plantilla.

    Inyecta nombre, objetivo, mecánicas, reglas y condiciones de victoria/derrota del
    juego (§9), seguido del contrato de coordenadas (§3) y el catálogo de acciones (§5).
    Es estable durante toda la sesión; lo que cambia turno a turno va en el `context`.
    """

    mechanics = _bullet_list(game.mechanics) or "  (sin mecanicas declaradas)"
    rules = _bullet_list(game.rules) or "  (sin reglas declaradas)"

    return (
        f"Eres un agente autonomo que juega a '{game.name}'.\n"
        f"Descripcion: {game.description}\n"
        f"Objetivo: {game.objective}\n\n"
        f"Mecanicas:\n{mechanics}\n\n"
        f"Reglas:\n{rules}\n\n"
        f"Condicion de victoria: {game.win_condition}\n"
        f"Condicion de derrota: {game.lose_condition}\n\n"
        f"{_COORD_CONTRACT}\n\n"
        "En cada turno recibiras una captura anotada del juego. Observa el estado, "
        "razona el mejor movimiento y elige UNA accion del siguiente catalogo:\n"
        f"{_ACTION_CATALOG}\n\n"
        "Responde EXCLUSIVAMENTE con un objeto que cumpla el esquema AgentDecision "
        "(observation, reasoning, action, confidence en [0,1], done)."
    )


def build_context(history: Sequence[Any]) -> str:
    """Resume la memoria de sesión reciente para el `context` del nodo `reason` (§7).

    Toma las últimas `_CONTEXT_WINDOW` entradas de `history` y las formatea como una
    breve crónica «vi … e hice …». En el primer ciclo (historial vacío) devuelve una
    nota de arranque. Sirve para que el modelo no repita acciones ni entre en bucles.
    """

    recent = _recent_entries(history)
    if not recent:
        return (
            "Es el primer ciclo de la partida: aun no hay acciones previas. "
            "Observa la pantalla y decide el primer movimiento."
        )

    lines = [_format_history_line(entry) for entry in recent]
    return "Historial reciente de la sesion (mas antiguo primero):\n" + "\n".join(lines)


def build_recovery_prompt(game: GameSpec) -> str:
    """*System prompt* del nodo `recover`: misma base que `reason` + foco en el atasco.

    Reutiliza `build_system_prompt` para no divergir del contrato del juego y añade la
    instrucción de recuperación: el último plan no progresó, hay que cambiar de enfoque.
    """

    return (
        f"{build_system_prompt(game)}\n\n"
        "[MODO RECUPERACION] Tus ultimas acciones NO cambiaron la pantalla: estas "
        "atascado en un bucle. Replantea el estado desde cero y elige una accion "
        "CLARAMENTE DISTINTA a las recientes (otra direccion, otra zona, u observar)."
    )


def build_recovery_context(history: Sequence[Any], *, stuck_count: int) -> str:
    """`context` del nodo `recover`: el historial reciente marcado como atasco.

    Antepone una advertencia con el `stuck_count` actual al resumen de `build_context`,
    para que el modelo vea explicitamente cuántos ciclos lleva sin progresar.
    """

    return (
        f"[ATASCO] Llevas {stuck_count} ciclos sin que la pantalla cambie. "
        "Las acciones recientes no funcionan; prueba algo diferente.\n\n"
        f"{build_context(history)}"
    )


def _recent_entries(history: Sequence[Any]) -> list[Any]:
    """Últimas `_CONTEXT_WINDOW` entradas de `history` que tengan forma de ciclo."""

    usable = [e for e in history if isinstance(e, dict) and "action" in e]
    return usable[-_CONTEXT_WINDOW:]


def _format_history_line(entry: dict[str, Any]) -> str:
    """Formatea una entrada de `history` como una línea «paso N: vi … e hice …»."""

    step = entry.get("step", "?")
    observation = str(entry.get("observation", "")).strip() or "(sin observacion)"
    action = entry.get("action")
    summary = _summarize_action(action) if isinstance(action, Action) else str(action)
    return f"  - Paso {step}: vi \"{observation}\"; hice {summary}."


def _summarize_action(action: Action) -> str:
    """Resumen compacto de una `Action` para el historial (tipo + coords/teclas)."""

    kind = action.type.value
    if action.type in (ActionType.KEY, ActionType.HOTKEY):
        return f"{kind}({'+'.join(action.keys or [])})"
    if action.type == ActionType.DRAG:
        return (
            f"{kind}({_fmt(action.x)},{_fmt(action.y)}"
            f"->{_fmt(action.x2)},{_fmt(action.y2)})"
        )
    if action.x is not None and action.y is not None:
        return f"{kind}({_fmt(action.x)},{_fmt(action.y)})"
    return kind


def _fmt(value: float | None) -> str:
    """Formatea una coordenada normalizada a dos decimales (o `?` si falta)."""

    return f"{value:.2f}" if value is not None else "?"


def _bullet_list(items: Sequence[str]) -> str:
    """Convierte una lista en viñetas indentadas para el *system prompt*."""

    return "\n".join(f"  - {item}" for item in items)
