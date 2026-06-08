"""Ciclo de vida de la sesión: aloja el bucle del agente en FastAPI (Fase 6, §6).

Regla dura de CLAUDE.md: **el bucle del agente vive en FastAPI, nunca en Streamlit**.
Aquí se compila el grafo de la Fase 5 por sesión y se ejecuta en un **hilo dedicado**
con una cola de control (decisión confirmada en el plan, pregunta abierta #2): `pyautogui`
y el grafo son síncronos y bloqueantes, así que un `threading.Thread` por sesión encaja
de forma natural y no bloquea el *event loop* de FastAPI.

Reparto:

- `SessionManager` — registro de sesiones por `session_id`. `start` compila el grafo y
  lanza el hilo; `stop` lo detiene y **descarta** la sesión del registro (cada `Session`
  tiene su propio `MemorySaver`, así que descartarla aísla por completo una sesión de
  otra — independencia entre sesiones, §7).
- `Session` — una partida: hilo de fondo + primitivas de control (pausa/reanudar/abortar)
  y la **compuerta del modo paso a paso** (`approve`/`step`), que libera la acción
  pendiente cuando el grafo se interrumpe antes de `execute` (§4).

El módulo solo conoce el *contrato* del grafo compilado (`stream`/`get_state`/
`update_state`), no su construcción: `build_session_graph` la encapsula y es inyectable
para poder *stubbear* el grafo en los tests (sin pantalla ni LLM reales).
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Iterable, Protocol
from uuid import uuid4

from agent.graph import build_graph, initial_state
from agent.state import GameConfig
from llm.base import Action, ActionType, AgentDecision
from llm.factory import build_llm
from osio.executor import ActionExecutor
from tracing.store import TraceEntry, TraceStore


class Status:
    """Estados de una sesión que la API expone (superconjunto del `status` del grafo).

    `running`/`done`/`error` espejan el ciclo; `paused` y `awaiting_approval` son
    estados de *control* propios de la sesión (no del grafo): pausa en modo `auto` y
    espera de aprobación humana en modo `step`. `stopped` = abortada y descartada.
    """

    RUNNING = "running"
    PAUSED = "paused"
    AWAITING_APPROVAL = "awaiting_approval"
    DONE = "done"
    ERROR = "error"
    STOPPED = "stopped"


class _Gate:
    """Comandos de la compuerta del modo paso a paso (cola interna del hilo)."""

    APPROVE = "approve"
    REJECT = "reject"
    STOP = "stop"


class CompiledGraph(Protocol):
    """Contrato mínimo del grafo compilado que usa la sesión (lo cumple LangGraph).

    Declarado como `Protocol` para que los tests puedan inyectar un doble sin depender
    del runtime real de LangGraph (que necesitaría pantalla y LLM reales).
    """

    def stream(
        self, input: Any, config: dict, *, stream_mode: str = ...
    ) -> Iterable[dict]: ...

    def get_state(self, config: dict) -> Any: ...

    def update_state(
        self, config: dict, values: dict, *, as_node: str | None = ...
    ) -> Any: ...


#: Firma de la fábrica de grafo inyectable. Recibe la config de la partida y el almacén
#: de traza (que el nodo `execute` usa para persistir), y devuelve el grafo compilado.
GraphBuilder = Callable[[GameConfig, "TraceStore | None"], CompiledGraph]


def build_session_graph(config: GameConfig, store: TraceStore | None) -> CompiledGraph:
    """Fábrica por defecto: ensambla el grafo real de la Fase 5 desde la config (§5).

    Cambiar de proveedor (lmstudio ↔ gemini) es solo `config.llm` (la fábrica de LLM lo
    resuelve); el `ActionExecutor` se ata a la región fija de captura. Inyectable en
    `SessionManager` para sustituirlo por un doble en los tests.
    """

    llm = build_llm(config.llm)
    executor = ActionExecutor(config.capture.region)
    return build_graph(llm, executor, config.run, store=store)


class SessionNotFound(KeyError):
    """No existe una sesión con ese `session_id` (la API lo traduce a 404)."""


class SessionExists(ValueError):
    """Ya hay una sesión activa con ese `session_id` (la API lo traduce a 409)."""


class Session:
    """Una partida alojada en un hilo de fondo, con control de pausa/paso/abortar.

    El hilo ejecuta el grafo por *segmentos* con `graph.stream`: en modo `auto` un
    segmento recorre la partida entera hasta `done`/`max_steps`; en modo `step` el grafo
    se interrumpe antes de `execute` y el segmento acaba con una acción pendiente que la
    compuerta humana libera (`approve`) o rechaza (`reject`, se sustituye por `wait`).

    Sincronización (sin bloquear el *event loop* de FastAPI):

    - `_pause_gate` (Event) — abierto = corriendo; cerrado = pausa. El hilo se bloquea
      entre ciclos del modo `auto` cuando está cerrado.
    - `_gate_q` (Queue) — comandos de la compuerta del modo `step`; el hilo se bloquea
      en `get()` esperando `approve`/`reject`/`stop`.
    - `_stop_event` — corta el bucle desde cualquier punto (pausa o compuerta).
    """

    #: Holgura del `recursion_limit` de LangGraph respecto a `max_steps`: en modo `auto`
    #: una sola llamada a `stream` recorre toda la partida (≈5-7 supersteps/ciclo, más
    #: los de `recover`), así que el límite debe cubrirla con margen. El corte real del
    #: bucle es `max_steps` (arista de `reason`), no este límite (ver `graph.build_graph`).
    _RECURSION_MARGIN = 10

    def __init__(
        self,
        session_id: str,
        graph: CompiledGraph,
        config: GameConfig,
        *,
        store: TraceStore | None = None,
    ) -> None:
        self.session_id = session_id
        self._graph = graph
        self._config = config
        self._store = store
        self._mode = config.run.mode

        self._thread_config = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": config.run.max_steps * self._RECURSION_MARGIN
            + self._RECURSION_MARGIN,
        }

        self._lock = threading.Lock()
        self._status = Status.RUNNING
        self._error: str | None = None

        self._stop_event = threading.Event()
        self._pause_gate = threading.Event()
        self._pause_gate.set()  # arranca corriendo (no pausado)
        self._gate_q: queue.Queue[str] = queue.Queue()

        self._thread = threading.Thread(
            target=self._run, name=f"session-{session_id}", daemon=True
        )

    # --- Ciclo de vida -------------------------------------------------------------

    def start(self) -> None:
        """Lanza el hilo de fondo que ejecuta el bucle del agente."""

        self._thread.start()

    def stop(self, *, timeout: float = 10.0) -> None:
        """Aborta el bucle desde cualquier estado (corriendo, en pausa o en compuerta).

        Despierta al hilo esté donde esté bloqueado y lo une. Idempotente.
        """

        self._stop_event.set()
        self._pause_gate.set()  # desbloquea una pausa de modo `auto`
        self._gate_q.put(_Gate.STOP)  # desbloquea la compuerta de modo `step`
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._set_status(Status.STOPPED)

    # --- Control (lo invocan los endpoints, en el hilo de FastAPI) -----------------

    def pause(self) -> None:
        """Pausa el bucle entre ciclos (modo `auto`). No-op si ya está terminado."""

        if self._is_terminal():
            return
        self._pause_gate.clear()
        self._set_status(Status.PAUSED)

    def resume(self) -> None:
        """Reanuda un bucle pausado (modo `auto`)."""

        if self._is_terminal():
            return
        self._pause_gate.set()
        self._set_status(Status.RUNNING)

    def approve(self, accepted: bool = True) -> None:
        """Resuelve la acción pendiente del modo `step`: ejecutar o saltar (§4).

        `accepted=True` reanuda y ejecuta la acción propuesta; `accepted=False` la
        rechaza (el hilo la sustituye por `wait` y re-observa). No-op si no hay nada
        que aprobar (no estamos esperando en la compuerta).
        """

        if self.status != Status.AWAITING_APPROVAL:
            return
        self._gate_q.put(_Gate.APPROVE if accepted else _Gate.REJECT)

    def step(self) -> None:
        """Avanza un ciclo en modo paso a paso (= aprobar la acción pendiente)."""

        self.approve(accepted=True)

    # --- Lectura (la sirven `/session/state` y `/session/trace`) -------------------

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    def state(self) -> dict[str, Any]:
        """Vista de estado para `/session/state`: estado + última decisión (§6)."""

        snapshot = self._graph.get_state(self._thread_config)
        values = getattr(snapshot, "values", None) or {}
        pending = getattr(snapshot, "next", None) or ()
        return {
            "session_id": self.session_id,
            "status": self.status,
            "step": values.get("step", 0),
            "stuck_count": values.get("stuck_count", 0),
            "decision": values.get("decision"),
            "awaiting_approval": "execute" in pending,
            "error": self._error,
        }

    def trace(self, *, offset: int = 0, limit: int | None = None) -> dict[str, Any]:
        """Entradas de traza paginadas para `/session/trace` (§8)."""

        entries: list[TraceEntry] = []
        total = 0
        if self._store is not None:
            entries = self._store.read(offset=offset, limit=limit)
            total = self._store.count()
        return {
            "session_id": self.session_id,
            "total": total,
            "offset": offset,
            "entries": entries,
        }

    # --- Hilo de fondo -------------------------------------------------------------

    def _run(self) -> None:
        """Bucle de la sesión: recorre el grafo por segmentos hasta terminar o abortar."""

        pending_input: Any = initial_state(self._config)
        try:
            while not self._stop_event.is_set():
                for _values in self._graph.stream(
                    pending_input, self._thread_config, stream_mode="values"
                ):
                    if self._stop_event.is_set():
                        return
                    # Pausa de modo `auto`: el hilo se suspende entre supersteps.
                    self._pause_gate.wait()
                    if self._stop_event.is_set():
                        return
                pending_input = None  # los segmentos siguientes reanudan el thread

                snapshot = self._graph.get_state(self._thread_config)
                if not getattr(snapshot, "next", None):
                    self._set_status(Status.DONE)
                    return
                # Modo `step`: interrumpido antes de `execute` → esperar la compuerta.
                if not self._await_gate(snapshot):
                    return  # stop
        except Exception as exc:  # noqa: BLE001 — un fallo no debe colgar el hilo en silencio
            self._fail(exc)

    def _await_gate(self, snapshot: Any) -> bool:
        """Bloquea hasta la decisión humana del modo `step`. Devuelve `False` si stop.

        `approve` reanuda tal cual; `reject` sustituye la acción pendiente por `wait`
        (vía `update_state` sobre el nodo `reason`) para saltarla y re-observar, igual
        que el camino de rechazo del grafo de la Fase 5.
        """

        self._set_status(Status.AWAITING_APPROVAL)
        command = self._gate_q.get()
        if command == _Gate.STOP:
            return False
        if command == _Gate.REJECT:
            values = getattr(snapshot, "values", None) or {}
            self._graph.update_state(
                self._thread_config,
                {"decision": _rejected_decision(values.get("decision"))},
                as_node="reason",
            )
        self._set_status(Status.RUNNING)
        return True

    def _set_status(self, status: str) -> None:
        with self._lock:
            # No pisar un estado terminal (done/error) con uno de control.
            if self._status in (Status.DONE, Status.ERROR) and status in (
                Status.RUNNING,
                Status.PAUSED,
                Status.AWAITING_APPROVAL,
            ):
                return
            self._status = status

    def _fail(self, exc: Exception) -> None:
        with self._lock:
            self._error = f"{type(exc).__name__}: {exc}"
            self._status = Status.ERROR

    def _is_terminal(self) -> bool:
        return self.status in (Status.DONE, Status.ERROR, Status.STOPPED)


class SessionManager:
    """Registro de sesiones activas; cada `start` lanza una, cada `stop` la descarta.

    El grafo se construye con `graph_builder` (inyectable para *stubbear* en tests). Al
    descartar una sesión en `stop`, su grafo y `MemorySaver` quedan sin referencias →
    independencia total entre sesiones (§7): una sesión nueva con el mismo `session_id`
    arranca desde cero.
    """

    def __init__(
        self,
        *,
        graph_builder: GraphBuilder = build_session_graph,
        trace_root: str = "traces",
    ) -> None:
        self._builder = graph_builder
        self._trace_root = trace_root
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def start(
        self, config: GameConfig, *, session_id: str | None = None
    ) -> Session:
        """Compila el grafo, registra la sesión y lanza su hilo de fondo."""

        session_id = session_id or uuid4().hex
        with self._lock:
            if session_id in self._sessions:
                raise SessionExists(session_id)
            store = TraceStore(session_id, root=self._trace_root)
            graph = self._builder(config, store)
            session = Session(session_id, graph, config, store=store)
            self._sessions[session_id] = session
        session.start()
        return session

    def get(self, session_id: str) -> Session:
        """Devuelve la sesión o levanta `SessionNotFound`."""

        with self._lock:
            try:
                return self._sessions[session_id]
            except KeyError as exc:
                raise SessionNotFound(session_id) from exc

    def stop(self, session_id: str) -> None:
        """Aborta la sesión y la **descarta** del registro (descarta su thread)."""

        session = self.get(session_id)
        session.stop()
        with self._lock:
            self._sessions.pop(session_id, None)

    def stop_all(self) -> None:
        """Aborta y descarta todas las sesiones (apagado de la API / *teardown*)."""

        for session_id in list(self._sessions):
            try:
                self.stop(session_id)
            except SessionNotFound:
                pass


def _rejected_decision(decision: AgentDecision | None) -> AgentDecision:
    """Decisión equivalente a la rechazada pero con acción `wait` (saltar y re-observar).

    Conserva la observación/razonamiento de contexto y deja `confidence=0`; el nodo
    `execute` la marca como `skipped` (no toca el SO), igual que el rechazo del grafo.
    """

    return AgentDecision(
        observation=decision.observation if decision is not None else "",
        reasoning="Acción rechazada por el humano (modo paso a paso); se re-observa.",
        action=Action(type=ActionType.WAIT),
        confidence=0.0,
        done=False,
    )
