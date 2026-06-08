"""Tests de la API de control (Fase 6) con `TestClient` y el grafo *stubbeado*.

Sin pantalla, ratón ni LLM reales: el `SessionManager` se inyecta con un `graph_builder`
que devuelve un `FakeGraph` (modela `stream`/`get_state`/`update_state` del grafo de la
Fase 5). Se verifican los escenarios del plan: arrancar crea sesión+thread; `state`
refleja la última decisión; `approve` reanuda; `stop` descarta la sesión (404 después);
más el rechazo del modo paso a paso, pausa/reanudar en `auto` y la traza paginada.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from agent.state import (
    CaptureConfig,
    GameConfig,
    GameSpec,
    Grid,
    LLMConfig,
    Region,
    RunConfig,
)
from api.main import app, get_manager
from api.session import SessionManager, Status
from llm.base import Action, ActionType, AgentDecision
from tracing.store import TraceEntry


# --- Dobles y helpers --------------------------------------------------------------


def _config(*, mode: str = "auto", max_steps: int = 10) -> dict:
    """`GameConfig` serializado (lo que la UI mandaría a `/session/start`)."""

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
        run=RunConfig(mode=mode, max_steps=max_steps, stuck_threshold=4),
    ).model_dump(mode="json")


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


class _Snap:
    def __init__(self, values: dict, next_: tuple) -> None:
        self.values = values
        self.next = next_


class FakeGraph:
    """Doble del grafo compilado: `stream` por segmentos, `get_state`, `update_state`.

    `auto`: un único `stream` recorre la partida hasta una decisión `done`. `step`: cada
    `stream` produce una decisión y deja `next=("execute",)` (interrupción antes de
    `execute`), salvo que la decisión sea `done`. Registra `stream_calls` y `updates`
    para que los tests comprueben reanudación y rechazo.
    """

    def __init__(
        self, *, mode: str, decisions: list[AgentDecision], cycle_delay: float = 0.0
    ) -> None:
        self.mode = mode
        self._decisions = decisions
        self.cycle_delay = cycle_delay
        self.stream_calls = 0
        self.updates: list[tuple[dict, str | None]] = []
        self._i = 0
        self._lock = threading.Lock()
        self._values = {
            "step": 0,
            "stuck_count": 0,
            "decision": None,
            "status": "running",
        }
        self._next: tuple = ()

    def _advance(self) -> AgentDecision:
        with self._lock:
            decision = self._decisions[min(self._i, len(self._decisions) - 1)]
            self._i += 1
            self._values = {
                **self._values,
                "step": self._values["step"] + 1,
                "decision": decision,
                "status": "done" if decision.done else "running",
            }
        return decision

    def _values_copy(self) -> dict:
        with self._lock:
            return dict(self._values)

    def stream(self, _input, _config, *, stream_mode: str = "values"):
        with self._lock:
            self.stream_calls += 1
        if self.mode == "auto":
            while True:
                decision = self._advance()
                if self.cycle_delay:
                    time.sleep(self.cycle_delay)
                yield self._values_copy()
                if decision.done:
                    with self._lock:
                        self._next = ()
                    return
        else:
            decision = self._advance()
            yield self._values_copy()
            with self._lock:
                self._next = () if decision.done else ("execute",)

    def get_state(self, _config) -> _Snap:
        with self._lock:
            return _Snap(dict(self._values), self._next)

    def update_state(self, _config, values: dict, *, as_node: str | None = None):
        with self._lock:
            self._values = {**self._values, **values}
            self.updates.append((dict(values), as_node))


def _wait(predicate, timeout: float = 3.0, interval: float = 0.01) -> bool:
    """Espera (poll) a que `predicate` sea cierto; devuelve su último valor."""

    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


@pytest.fixture
def make_client(tmp_path):
    """Factoría de `TestClient` con un `SessionManager` que sirve un `FakeGraph` dado."""

    created: list[tuple[SessionManager, TestClient]] = []

    def _make(graph: FakeGraph) -> tuple[TestClient, SessionManager]:
        manager = SessionManager(
            graph_builder=lambda _cfg, _store: graph, trace_root=str(tmp_path)
        )
        app.dependency_overrides[get_manager] = lambda: manager
        client = TestClient(app)
        created.append((manager, client))
        return client, manager

    yield _make

    for manager, client in created:
        manager.stop_all()
        client.close()
    app.dependency_overrides.clear()


# --- Escenarios del plan -----------------------------------------------------------


def test_start_creates_session_and_thread(make_client) -> None:
    client, manager = make_client(FakeGraph(mode="step", decisions=[_key()]))

    resp = client.post("/session/start", json={"config": _config(mode="step")})

    assert resp.status_code == 200
    session_id = resp.json()["session_id"]
    session = manager.get(session_id)  # registrada
    assert session._thread.is_alive()  # hilo de fondo lanzado


def test_state_reflects_last_decision(make_client) -> None:
    graph = FakeGraph(mode="step", decisions=[_key()])
    client, _ = make_client(graph)

    sid = client.post("/session/start", json={"config": _config(mode="step")}).json()[
        "session_id"
    ]

    # El grafo se interrumpe antes de ejecutar: la decisión queda visible y pendiente.
    assert _wait(
        lambda: client.get("/session/state", params={"session_id": sid}).json()[
            "status"
        ]
        == Status.AWAITING_APPROVAL
    )
    state = client.get("/session/state", params={"session_id": sid}).json()
    assert state["awaiting_approval"] is True
    assert state["decision"]["action"]["type"] == "key"
    assert state["step"] == 1


def test_approve_resumes_execution(make_client) -> None:
    graph = FakeGraph(mode="step", decisions=[_key(), _done()])
    client, _ = make_client(graph)

    sid = client.post("/session/start", json={"config": _config(mode="step")}).json()[
        "session_id"
    ]
    assert _wait(lambda: graph.stream_calls == 1)

    resp = client.post("/session/approve", json={"session_id": sid, "accepted": True})
    assert resp.status_code == 200

    # Aprobar reanuda: un segundo segmento de `stream` que llega a `done`.
    assert _wait(lambda: graph.stream_calls == 2)
    assert _wait(
        lambda: client.get("/session/state", params={"session_id": sid}).json()[
            "status"
        ]
        == Status.DONE
    )


def test_reject_skips_action_and_reobserves(make_client) -> None:
    graph = FakeGraph(mode="step", decisions=[_key(), _key()])
    client, _ = make_client(graph)

    sid = client.post("/session/start", json={"config": _config(mode="step")}).json()[
        "session_id"
    ]
    assert _wait(lambda: graph.stream_calls == 1)

    client.post("/session/approve", json={"session_id": sid, "accepted": False})

    # Rechazar = sustituir la acción pendiente por `wait` (vía update_state) y re-observar.
    assert _wait(lambda: len(graph.updates) == 1)
    values, as_node = graph.updates[0]
    assert as_node == "reason"
    assert values["decision"].action.type is ActionType.WAIT
    assert _wait(
        lambda: client.get("/session/state", params={"session_id": sid}).json()[
            "status"
        ]
        == Status.AWAITING_APPROVAL
    )


def test_stop_discards_session(make_client) -> None:
    graph = FakeGraph(mode="step", decisions=[_key()])
    client, manager = make_client(graph)

    sid = client.post("/session/start", json={"config": _config(mode="step")}).json()[
        "session_id"
    ]
    assert _wait(
        lambda: client.get("/session/state", params={"session_id": sid}).json()[
            "status"
        ]
        == Status.AWAITING_APPROVAL
    )

    resp = client.post("/session/stop", json={"session_id": sid})
    assert resp.status_code == 200
    assert resp.json()["status"] == Status.STOPPED

    # Descartada: ya no se puede consultar (independencia entre sesiones).
    assert client.get("/session/state", params={"session_id": sid}).status_code == 404
    with pytest.raises(Exception):
        manager.get(sid)


def test_pause_and_resume_auto_loop(make_client) -> None:
    graph = FakeGraph(mode="auto", decisions=[_key()], cycle_delay=0.02)  # nunca done
    client, _ = make_client(graph)

    sid = client.post("/session/start", json={"config": _config(mode="auto")}).json()[
        "session_id"
    ]

    pause = client.post("/session/pause", json={"session_id": sid})
    assert pause.status_code == 200
    assert pause.json()["status"] == Status.PAUSED

    resume = client.post("/session/resume", json={"session_id": sid})
    assert resume.json()["status"] == Status.RUNNING


def test_trace_endpoint_paginates(make_client) -> None:
    graph = FakeGraph(mode="step", decisions=[_key()])
    client, manager = make_client(graph)

    sid = client.post("/session/start", json={"config": _config(mode="step")}).json()[
        "session_id"
    ]
    # Sembrar la traza directamente en el almacén de la sesión (el FakeGraph no escribe).
    store = manager.get(sid)._store
    for step in range(3):
        store.append(
            TraceEntry(
                step=step,
                ts=0.0,
                thumbnail_path=f"{step:04d}.png",
                observation="o",
                reasoning="r",
                action=Action(type=ActionType.KEY, keys=["left"]),
                exec_status="ok",
                confidence=0.5,
                provider="lmstudio",
                latency_ms=1,
            )
        )

    resp = client.get(
        "/session/trace", params={"session_id": sid, "offset": 1, "limit": 1}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert body["offset"] == 1
    assert [e["step"] for e in body["entries"]] == [1]


# --- Errores de la API -------------------------------------------------------------


def test_unknown_session_is_404(make_client) -> None:
    client, _ = make_client(FakeGraph(mode="step", decisions=[_key()]))
    assert client.get("/session/state", params={"session_id": "nope"}).status_code == 404


def test_duplicate_session_id_is_409(make_client) -> None:
    client, _ = make_client(FakeGraph(mode="step", decisions=[_key()]))
    body = {"config": _config(mode="step"), "session_id": "fixed"}

    assert client.post("/session/start", json=body).status_code == 200
    assert client.post("/session/start", json=body).status_code == 409


def test_start_requires_exactly_one_config_source(make_client) -> None:
    client, _ = make_client(FakeGraph(mode="step", decisions=[_key()]))
    # Ni config ni config_path → 422 (validación del cuerpo).
    assert client.post("/session/start", json={}).status_code == 422
