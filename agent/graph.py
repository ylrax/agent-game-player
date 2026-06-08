"""Ensamblaje del ciclo cognitivo como grafo de LangGraph (Fase 5, §4).

`build_graph` cablea los nodos de `agent.nodes` como una máquina de estados explícita
y la compila con `MemorySaver` (memoria de sesión por `thread_id = session_id`). Las
aristas condicionales implementan las dos decisiones del ciclo (§4):

- tras `reason`: `done` o `step >= max_steps` → END; si no → `execute`.
- tras `verify`: `stuck_count > stuck_threshold` → `recover`; si no → vuelta a `capture`.

El modo paso a paso (§3) es `interrupt_before=["execute"]`: el grafo se detiene con la
decisión ya tomada para que la capa de API (Fase 6) la muestre y espere aprobación;
reanudar con `invoke(None, config)` ejecuta, y rechazar = fijar la acción a `wait` con
`update_state` antes de reanudar (queda como `skipped` y se re-observa).

`build_graph` recibe solo lo que necesitan las aristas (`RunConfig`) y los nodos por
cierre (`llm`, `executor`, `store`); el resto —región, rejilla, juego, proveedor— viaja
en `state["config"]` (el `GameConfig` que siembra `initial_state`).
"""

from __future__ import annotations

from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    make_execute_node,
    make_reason_node,
    make_recover_node,
    n_annotate,
    n_capture,
    n_verify,
)
from agent.state import AgentState, GameConfig, RunConfig
from llm.base import VisionLLM
from osio.executor import ActionExecutor
from tracing.store import TraceStore


def build_graph(
    llm: VisionLLM,
    executor: ActionExecutor,
    run: RunConfig,
    *,
    store: TraceStore | None = None,
):
    """Compila el grafo del ciclo contra las interfaces de las fases 1–4.

    `llm` y `executor` se inyectan en los nodos correspondientes (intercambiables);
    `run` parametriza las aristas (límites del bucle) y el modo de interrupción; `store`
    —opcional— persiste la traza por ciclo (sin él, el grafo es testeable en aislamiento).

    Nota para el llamador (Fase 6): en partidas largas el bucle supera el
    `recursion_limit` por defecto de LangGraph (25); pasar `config={"recursion_limit": …}`
    holgado respecto a `max_steps`. El corte real del bucle es `max_steps`, no ese límite.
    """

    g = StateGraph(AgentState)
    g.add_node("capture", n_capture)
    g.add_node("annotate", n_annotate)
    g.add_node("reason", make_reason_node(llm))
    g.add_node("execute", make_execute_node(executor, store))
    g.add_node("verify", n_verify)
    g.add_node("recover", make_recover_node(llm))

    g.add_edge(START, "capture")
    g.add_edge("capture", "annotate")
    g.add_edge("annotate", "reason")

    # Tras razonar: terminar (done/max_steps) o ejecutar la acción.
    g.add_conditional_edges(
        "reason", _route_after_reason(run), {"END": END, "execute": "execute"}
    )
    g.add_edge("execute", "verify")

    # Tras verificar: recuperar si hay atasco, si no seguir el bucle.
    g.add_conditional_edges(
        "verify", _route_after_verify(run), {"recover": "recover", "capture": "capture"}
    )
    g.add_edge("recover", "execute")

    interrupt = ["execute"] if run.mode == "step" else None
    return g.compile(checkpointer=MemorySaver(), interrupt_before=interrupt)


def initial_state(config: GameConfig) -> AgentState:
    """Estado inicial sembrado para arrancar una sesión con el grafo.

    Lo consume el llamador (tests y la capa de API de Fase 6) al invocar el grafo:
    fija el `config` inmutable de la sesión y deja los acumuladores a cero.
    """

    return {
        "config": config,
        "frame": b"",
        "frame_annotated": b"",
        "decision": None,
        "history": [],
        "trace": [],
        "step": 0,
        "stuck_count": 0,
        "status": "running",
    }


def _route_after_reason(run: RunConfig) -> Callable[[AgentState], str]:
    """Arista tras `reason`: END si la decisión es `done` o se agotó `max_steps`."""

    def route(state: AgentState) -> str:
        decision = state["decision"]
        if (decision is not None and decision.done) or state["step"] >= run.max_steps:
            return "END"
        return "execute"

    return route


def _route_after_verify(run: RunConfig) -> Callable[[AgentState], str]:
    """Arista tras `verify`: `recover` si el atasco supera el umbral, si no `capture`."""

    def route(state: AgentState) -> str:
        if state["stuck_count"] > run.stuck_threshold:
            return "recover"
        return "capture"

    return route
