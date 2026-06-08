"""Tests del grafo LangGraph ensamblado (Fase 5) con dobles.

Sin pantalla, ratón ni LLM reales: `VisionLLM` y `ActionExecutor` son falsos y la
captura está *monkeypatcheada* (`agent.nodes.capture_region`). Se verifican los cinco
escenarios del plan: camino feliz hasta `done`, corte por `max_steps`, atasco→`recover`,
modo paso a paso (interrupción/aprobar/rechazar) y la acumulación de `history`/`trace`
vía los reductores dentro del *thread*.
"""

from __future__ import annotations

import io
import itertools

import pytest
from PIL import Image

from agent import nodes
from agent.graph import build_graph, initial_state
from agent.state import (
    CaptureConfig,
    GameConfig,
    GameSpec,
    Grid,
    LLMConfig,
    Region,
    RunConfig,
)
from llm.base import Action, ActionType, AgentDecision
from tracing.store import TraceEntry


# --- Helpers y dobles --------------------------------------------------------------


def _png(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), color).save(buf, format="PNG")
    return buf.getvalue()


def _config(*, mode: str = "auto", max_steps: int = 10, stuck_threshold: int = 4) -> GameConfig:
    return GameConfig(
        game=GameSpec(
            name="2048",
            description="d",
            objective="o",
            mechanics=["m"],
            rules=["r"],
            win_condition="w",
            lose_condition="l",
        ),
        capture=CaptureConfig(
            region=Region(left=0, top=0, width=100, height=100),
            grid=Grid(cols=4, rows=4),
            interval_s=1.0,
        ),
        llm=LLMConfig(provider="lmstudio", model="m", base_url="http://x"),
        run=RunConfig(mode=mode, max_steps=max_steps, stuck_threshold=stuck_threshold),
    )


def _key(done: bool = False) -> AgentDecision:
    return AgentDecision(
        observation="obs",
        reasoning="raz",
        action=Action(type=ActionType.KEY, keys=["left"]),
        confidence=0.8,
        done=done,
    )


def _done() -> AgentDecision:
    return AgentDecision(
        observation="fin",
        reasoning="objetivo cumplido",
        action=Action(type=ActionType.DONE),
        confidence=0.95,
        done=True,
    )


class FakeVisionLLM:
    """Devuelve decisiones programadas en orden (repite la última al agotarlas)."""

    def __init__(self, decisions: list[AgentDecision]) -> None:
        self.decisions = decisions
        self.calls: list[dict] = []
        self._i = 0

    def decide(self, *, image_png, system_prompt, context) -> AgentDecision:
        self.calls.append({"system_prompt": system_prompt, "context": context})
        decision = self.decisions[min(self._i, len(self.decisions) - 1)]
        self._i += 1
        return decision


class FakeExecutor:
    """Registra las acciones ejecutadas sin tocar el SO."""

    def __init__(self) -> None:
        self.actions: list[Action] = []

    def run(self, action: Action) -> None:
        self.actions.append(action)


def _changing_capture():
    """Captura falsa que alterna blanco/negro: cada par de frames difiere (no atasco)."""

    counter = itertools.count(1)

    def capture(region) -> bytes:
        return _png((255, 255, 255)) if next(counter) % 2 else _png((0, 0, 0))

    return capture


def _static_capture():
    """Captura falsa constante: la pantalla nunca cambia (fuerza el atasco)."""

    return lambda region: _png((10, 20, 30))


def _thread(name: str) -> dict:
    return {"configurable": {"thread_id": name}}


# --- Escenarios del plan -----------------------------------------------------------


def test_happy_path_runs_nodes_and_ends_on_done(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "capture_region", _changing_capture())
    llm = FakeVisionLLM([_key(), _done()])
    executor = FakeExecutor()
    graph = build_graph(llm, executor, _config().run)

    final = graph.invoke(initial_state(_config()), _thread("happy"))

    assert final["status"] == "done"
    assert final["decision"].done is True
    # Solo el primer ciclo ejecutó (el segundo terminó en `reason` por done).
    assert len(executor.actions) == 1
    assert executor.actions[0].type is ActionType.KEY


def test_max_steps_cuts_the_loop(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "capture_region", _changing_capture())
    llm = FakeVisionLLM([_key()])  # nunca termina por done
    executor = FakeExecutor()
    cfg = _config(max_steps=2)
    graph = build_graph(llm, executor, cfg.run)

    final = graph.invoke(initial_state(cfg), _thread("maxsteps"))

    assert final["step"] == 2
    # En el paso 2 `reason` enruta a END antes de ejecutar: solo 1 ejecución.
    assert len(executor.actions) == 1


def test_stuck_triggers_recover(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "capture_region", _static_capture())
    llm = FakeVisionLLM([_key()])
    executor = FakeExecutor()
    cfg = _config(max_steps=3, stuck_threshold=1)
    graph = build_graph(llm, executor, cfg.run)

    final = graph.invoke(initial_state(cfg), _thread("stuck"))

    # Se invocó el nodo recover (segundo prompt de LLM con marca de recuperación).
    assert any("[MODO RECUPERACION]" in c["system_prompt"] for c in llm.calls)
    # Ejecutó en los ciclos normales y en el re-intento del recover.
    assert len(executor.actions) >= 2
    assert final["step"] == 3


def test_step_mode_interrupts_before_execute_and_approve_resumes(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "capture_region", _changing_capture())
    llm = FakeVisionLLM([_key()])
    executor = FakeExecutor()
    cfg = _config(mode="step", max_steps=5)
    graph = build_graph(llm, executor, cfg.run)
    cfg_thread = _thread("step-approve")

    # Primer tramo: captura→anota→razona y SE DETIENE antes de ejecutar.
    graph.invoke(initial_state(cfg), cfg_thread)
    snapshot = graph.get_state(cfg_thread)
    assert snapshot.next == ("execute",)  # interrumpido justo antes de execute
    assert executor.actions == []  # aún no ha actuado
    assert snapshot.values["decision"].action.type is ActionType.KEY

    # Aprobar = reanudar con invoke(None): ejecuta un ciclo y vuelve a interrumpirse.
    graph.invoke(None, cfg_thread)
    assert len(executor.actions) == 1


def test_step_mode_reject_skips_action_and_reobserves(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "capture_region", _changing_capture())
    llm = FakeVisionLLM([_key()])
    executor = FakeExecutor()
    cfg = _config(mode="step", max_steps=5)
    graph = build_graph(llm, executor, cfg.run)
    cfg_thread = _thread("step-reject")

    graph.invoke(initial_state(cfg), cfg_thread)

    # Rechazar = sustituir la acción pendiente por `wait` y reanudar: no se ejecuta.
    reject = AgentDecision(
        observation="obs",
        reasoning="rechazada por el humano",
        action=Action(type=ActionType.WAIT),
        confidence=0.0,
        done=False,
    )
    graph.update_state(cfg_thread, {"decision": reject}, as_node="reason")
    graph.invoke(None, cfg_thread)

    assert executor.actions == []  # la acción se saltó (wait = no-op)
    # Y re-observó: el grafo vuelve a quedar a la espera antes de ejecutar.
    assert graph.get_state(cfg_thread).next == ("execute",)


def test_history_and_trace_accumulate_via_reducers(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "capture_region", _changing_capture())
    llm = FakeVisionLLM([_key(), _key(), _done()])
    executor = FakeExecutor()
    cfg = _config(max_steps=10)
    graph = build_graph(llm, executor, cfg.run)

    final = graph.invoke(initial_state(cfg), _thread("accum"))

    # 3 llamadas a reason (2 ejecutadas + 1 done); 2 ciclos ejecutaron → 2 trazas.
    assert len(final["history"]) == 3
    assert all(isinstance(e, dict) and e["kind"] == "reason" for e in final["history"])
    assert len(final["trace"]) == 2
    assert all(isinstance(e, TraceEntry) for e in final["trace"])
    assert [e.step for e in final["trace"]] == [1, 2]
