"""Tests de `agent.prompts` (Fase 5): *system prompt* y memoria de sesión.

Texto puro, sin LLM ni I/O: se comprueba que el *system prompt* inyecta el bloque
`game:` y el contrato de coordenadas/acciones, que el `context` resume el historial
reciente (y arranca bien vacío) y que las variantes de recuperación marcan el atasco.
"""

from __future__ import annotations

from agent.prompts import (
    build_context,
    build_recovery_context,
    build_recovery_prompt,
    build_system_prompt,
)
from agent.state import GameSpec
from llm.base import Action, ActionType

GAME = GameSpec(
    name="2048",
    description="Puzzle en cuadricula 4x4.",
    objective="Alcanzar la ficha 2048.",
    mechanics=["Las flechas mueven las fichas."],
    rules=["Tras cada movimiento aparece una ficha."],
    win_condition="Aparece una ficha 2048.",
    lose_condition="Tablero lleno sin fusiones.",
)


def _history_entry(step: int, action: Action, *, observation: str = "obs") -> dict:
    return {
        "step": step,
        "kind": "reason",
        "observation": observation,
        "reasoning": "raz",
        "action": action,
        "confidence": 0.5,
        "latency_ms": 10,
    }


def test_system_prompt_injects_game_and_contracts() -> None:
    prompt = build_system_prompt(GAME)

    # Bloque game:.
    assert "2048" in prompt
    assert GAME.objective in prompt
    assert GAME.win_condition in prompt
    assert GAME.lose_condition in prompt
    assert "Las flechas mueven las fichas." in prompt
    # Contrato de coordenadas y catálogo de acciones.
    assert "[0,1]" in prompt
    assert "double_click" in prompt and "hotkey" in prompt
    assert "AgentDecision" in prompt


def test_context_is_first_cycle_note_when_empty() -> None:
    ctx = build_context([])
    assert "primer ciclo" in ctx.lower()


def test_context_summarizes_recent_history() -> None:
    history = [
        _history_entry(1, Action(type=ActionType.KEY, keys=["left"]), observation="A"),
        _history_entry(2, Action(type=ActionType.CLICK, x=0.5, y=0.25), observation="B"),
    ]
    ctx = build_context(history)

    assert "Paso 1" in ctx and "Paso 2" in ctx
    assert "key(left)" in ctx
    assert "click(0.50,0.25)" in ctx
    assert "A" in ctx and "B" in ctx


def test_context_window_keeps_only_recent() -> None:
    history = [
        _history_entry(i, Action(type=ActionType.KEY, keys=["up"]), observation=f"o{i}")
        for i in range(20)
    ]
    ctx = build_context(history)
    # Solo entran las últimas entradas: la 0 queda fuera de la ventana.
    assert "Paso 19" in ctx
    assert "Paso 0:" not in ctx


def test_recovery_prompt_marks_recovery_mode() -> None:
    prompt = build_recovery_prompt(GAME)
    # Reutiliza la base del system prompt y añade el foco de recuperación.
    assert "2048" in prompt
    assert "[MODO RECUPERACION]" in prompt


def test_recovery_context_marks_stuck_count() -> None:
    ctx = build_recovery_context([], stuck_count=5)
    assert "[ATASCO]" in ctx
    assert "5" in ctx
