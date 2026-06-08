"""Tests unitarios de los nodos cognitivos (Fase 5) en aislamiento.

Cada nodo se prueba con dobles (`FakeVisionLLM`, `FakeExecutor`) y la captura
*monkeypatcheada* (`agent.nodes.capture_region`): sin pantalla, ratón ni LLM reales.
Se cubre captura/anotación, la llamada del razonador y su latencia en `history`, la
ejecución y su `TraceEntry` (incluida persistencia con `TraceStore`), la heurística de
atasco de `verify` y el reseteo de `stuck_count` en `recover`.
"""

from __future__ import annotations

import io

from PIL import Image

from agent import nodes
from agent.graph import initial_state
from agent.nodes import (
    _frames_differ,
    make_execute_node,
    make_reason_node,
    make_recover_node,
    n_annotate,
    n_capture,
    n_verify,
)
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
from tracing.store import TraceEntry, TraceStore


# --- Helpers y dobles --------------------------------------------------------------


def _png(color: tuple[int, int, int] = (10, 20, 30), size: tuple[int, int] = (40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _config(**run_kwargs) -> GameConfig:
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
        run=RunConfig(**run_kwargs) if run_kwargs else RunConfig(),
    )


def _decision(action: Action, *, done: bool = False, conf: float = 0.8) -> AgentDecision:
    return AgentDecision(
        observation="obs", reasoning="raz", action=action, confidence=conf, done=done
    )


class FakeVisionLLM:
    """`VisionLLM` falso: devuelve una decisión fija y registra los prompts recibidos."""

    def __init__(self, decision: AgentDecision) -> None:
        self.decision = decision
        self.calls: list[dict] = []

    def decide(self, *, image_png, system_prompt, context) -> AgentDecision:
        self.calls.append(
            {"image_png": image_png, "system_prompt": system_prompt, "context": context}
        )
        return self.decision


class FakeExecutor:
    """`ActionExecutor` falso: registra las acciones ejecutadas sin tocar el SO."""

    def __init__(self, *, fail: bool = False) -> None:
        self.actions: list[Action] = []
        self.fail = fail

    def run(self, action: Action) -> None:
        self.actions.append(action)
        if self.fail:
            raise RuntimeError("fallo simulado del ejecutor")


# --- capture / annotate ------------------------------------------------------------


def test_capture_grabs_frame_and_advances_step(monkeypatch) -> None:
    frame = _png()
    monkeypatch.setattr(nodes, "capture_region", lambda region: frame)
    state = initial_state(_config())

    out = n_capture(state)

    assert out["frame"] == frame
    assert out["step"] == 1  # 0 -> 1


def test_annotate_produces_gridded_frame() -> None:
    state = initial_state(_config())
    state["frame"] = _png()

    out = n_annotate(state)

    assert isinstance(out["frame_annotated"], bytes)
    assert out["frame_annotated"] != state["frame"]  # la rejilla altera los bytes


# --- reason ------------------------------------------------------------------------


def test_reason_calls_llm_and_records_history() -> None:
    decision = _decision(Action(type=ActionType.KEY, keys=["left"]))
    llm = FakeVisionLLM(decision)
    state = initial_state(_config())
    state["frame_annotated"] = _png()

    out = make_reason_node(llm)(state)

    assert out["decision"] is decision
    assert out["status"] == "running"
    assert len(llm.calls) == 1
    # El system prompt deriva del juego; el context es la nota de primer ciclo.
    assert "2048" in llm.calls[0]["system_prompt"]
    assert "primer ciclo" in llm.calls[0]["context"].lower()
    # history lleva la entrada con latencia (la reutiliza execute para la traza).
    [entry] = out["history"]
    assert entry["kind"] == "reason"
    assert entry["action"] is decision.action
    assert "latency_ms" in entry


def test_reason_sets_status_done_on_done_decision() -> None:
    decision = _decision(Action(type=ActionType.DONE), done=True)
    llm = FakeVisionLLM(decision)
    state = initial_state(_config())
    state["frame_annotated"] = _png()

    out = make_reason_node(llm)(state)
    assert out["status"] == "done"


# --- execute -----------------------------------------------------------------------


def _state_after_reason(decision: AgentDecision, latency_ms: int = 42) -> dict:
    state = initial_state(_config())
    state["frame_annotated"] = _png()
    state["decision"] = decision
    state["step"] = 1
    state["history"] = [
        {
            "step": 1,
            "kind": "reason",
            "observation": decision.observation,
            "reasoning": decision.reasoning,
            "action": decision.action,
            "confidence": decision.confidence,
            "latency_ms": latency_ms,
        }
    ]
    return state


def test_execute_runs_action_and_builds_trace() -> None:
    decision = _decision(Action(type=ActionType.KEY, keys=["left"]))
    executor = FakeExecutor()
    state = _state_after_reason(decision)

    out = make_execute_node(executor)(state)

    assert executor.actions == [decision.action]
    [entry] = out["trace"]
    assert isinstance(entry, TraceEntry)
    assert entry.exec_status == "ok"
    assert entry.provider == "lmstudio"
    assert entry.latency_ms == 42  # tomada de la entrada de history del ciclo
    assert entry.step == 1


def test_execute_skips_wait_and_done() -> None:
    executor = FakeExecutor()
    state = _state_after_reason(_decision(Action(type=ActionType.WAIT)))

    out = make_execute_node(executor)(state)

    assert executor.actions == []  # wait no actúa sobre el SO
    assert out["trace"][0].exec_status == "skipped"


def test_execute_records_error_without_raising() -> None:
    decision = _decision(Action(type=ActionType.CLICK, x=0.5, y=0.5))
    executor = FakeExecutor(fail=True)
    state = _state_after_reason(decision)

    out = make_execute_node(executor)(state)

    assert executor.actions == [decision.action]  # se intentó
    assert out["trace"][0].exec_status == "error"  # el fallo no tumba el grafo


def test_execute_persists_to_store_when_present(tmp_path) -> None:
    decision = _decision(Action(type=ActionType.KEY, keys=["right"]))
    executor = FakeExecutor()
    store = TraceStore("sess", root=tmp_path)
    state = _state_after_reason(decision)

    out = make_execute_node(executor, store)(state)

    # La miniatura se guardó y su ruta es la canónica del store.
    entry = out["trace"][0]
    assert entry.thumbnail_path == (tmp_path / "sess" / "0001.png").as_posix()
    assert (tmp_path / "sess" / "0001.png").exists()
    # Y la entrada se anexó al JSONL.
    assert store.read() == [entry]


# --- verify ------------------------------------------------------------------------


def test_verify_increments_stuck_when_screen_unchanged(monkeypatch) -> None:
    same = _png((10, 20, 30))
    monkeypatch.setattr(nodes, "capture_region", lambda region: same)
    state = initial_state(_config())
    state["frame"] = same
    state["stuck_count"] = 1

    out = n_verify(state)
    assert out["stuck_count"] == 2  # sin cambio -> +1


def test_verify_resets_stuck_when_screen_changes(monkeypatch) -> None:
    monkeypatch.setattr(nodes, "capture_region", lambda region: _png((255, 255, 255)))
    state = initial_state(_config())
    state["frame"] = _png((0, 0, 0))
    state["stuck_count"] = 3

    out = n_verify(state)
    assert out["stuck_count"] == 0  # cambió -> reset


def test_frames_differ_helper() -> None:
    assert _frames_differ(_png((0, 0, 0)), _png((255, 255, 255))) is True
    assert _frames_differ(_png((10, 20, 30)), _png((10, 20, 30))) is False


# --- recover -----------------------------------------------------------------------


def test_recover_resets_stuck_and_uses_recovery_prompt() -> None:
    decision = _decision(Action(type=ActionType.KEY, keys=["up"]))
    llm = FakeVisionLLM(decision)
    state = initial_state(_config())
    state["frame_annotated"] = _png()
    state["stuck_count"] = 5
    state["step"] = 3

    out = make_recover_node(llm)(state)

    assert out["decision"] is decision
    assert out["stuck_count"] == 0  # intento nuevo: sin reset el sub-bucle no terminaría
    assert "[MODO RECUPERACION]" in llm.calls[0]["system_prompt"]
    assert "[ATASCO]" in llm.calls[0]["context"]
    assert out["history"][0]["kind"] == "recover"
