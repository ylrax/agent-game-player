"""Nodos cognitivos del ciclo percibir→razonar→decidir→actuar→verificar (Fase 5, §3/§4).

Cada nodo es una función `AgentState -> dict` con la actualización parcial del estado;
LangGraph la fusiona con los reductores de `AgentState` (`history`/`trace` acumulan con
`operator.add`, el resto se sobrescribe). Los nodos solo conocen los contratos de las
fases 1–4 (`VisionLLM`, `ActionExecutor`, `capture_region`, `annotate_grid`, `TraceStore`),
nunca SDKs ni `pyautogui`/`mss` directamente.

Reparto de responsabilidades por nodo (§1):

- `n_capture`  — abre el ciclo: captura el frame crudo e incrementa `step`.
- `n_annotate` — superpone la rejilla de *grounding* sobre el frame.
- `reason`     — única llamada principal al `VisionLLM`; produce la `AgentDecision` y la
  anota en `history` (con la latencia medida, que `execute` reutiliza para la traza).
- `execute`    — actúa sobre el SO vía `ActionExecutor` y construye la `TraceEntry` del
  ciclo (es donde se conoce `exec_status`). `wait`/`done` no actúan (`skipped`).
- `n_verify`   — re-captura tras la acción y la compara con el frame previo (diferencia
  perceptual simple, sin dependencia extra); mantiene `stuck_count`.
- `recover`    — segunda llamada al LLM bajo atasco; replantea y **resetea `stuck_count`**
  para no quedar atrapado en el sub-bucle `recover→execute→verify→recover`.

Notas de diseño impuestas por los contratos congelados (Fase 1, no se tocan):

- `AgentState` no tiene un campo «frame previo», así que `n_verify` re-captura un frame
  post-acción y lo compara con `state["frame"]` (el de inicio de ciclo). Es la semántica
  correcta («¿mi accion cambio la pantalla?») sin ampliar el estado.
- La detección de cambio usa una diferencia perceptual simple con Pillow (re-escalar a
  gris + diferencia media). El spec §3 admite «hash perceptual o diferencia simple»; se
  elige la simple para no introducir `imagehash` (no está en las dependencias de Fase 0).
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable, Sequence
from typing import Any

from PIL import Image, ImageChops, ImageStat

from agent.prompts import (
    build_context,
    build_recovery_context,
    build_recovery_prompt,
    build_system_prompt,
)
from agent.state import AgentState
from llm.base import Action, ActionType, VisionLLM
from osio.annotate import annotate_grid
from osio.capture import capture_region
from osio.executor import ActionExecutor
from tracing.store import TraceEntry, TraceStore

#: Lado (px) al que se reduce cada frame para compararlos. Pequeño = barato y robusto a
#: ruido de compresión; suficiente para distinguir «la pantalla cambio» de «no cambio».
_DIFF_RESIZE = (32, 32)
#: Umbral de diferencia media normalizada [0,1] por debajo del cual dos frames se
#: consideran iguales (la pantalla no cambió → progreso nulo → posible atasco).
_DIFF_THRESHOLD = 0.02

#: Acciones que no tocan el SO: re-observar (`wait`) o fin de partida (`done`). En la
#: traza quedan como `skipped`; también es el camino de «rechazar» del modo paso a paso.
_NON_ACTING = (ActionType.WAIT, ActionType.DONE)


def n_capture(state: AgentState) -> dict[str, Any]:
    """Captura el fragmento fijo de pantalla y abre un nuevo ciclo (incrementa `step`)."""

    region = state["config"].capture.region
    frame = capture_region(region)
    return {"frame": frame, "step": state["step"] + 1}


def n_annotate(state: AgentState) -> dict[str, Any]:
    """Superpone la rejilla etiquetada de *grounding* sobre el frame capturado (§3)."""

    grid = state["config"].capture.grid
    return {"frame_annotated": annotate_grid(state["frame"], grid)}


def make_reason_node(llm: VisionLLM) -> Callable[[AgentState], dict[str, Any]]:
    """Crea el nodo `reason`: la llamada principal al `VisionLLM` del ciclo (§3).

    Cierra sobre `llm` (inyectado por la fábrica/grafo) para no acoplar el nodo a un
    proveedor. Mide la latencia de la llamada y la deja en la entrada de `history`, de
    donde `execute` la toma para la `TraceEntry` (la latencia es del LLM, no de la acción).
    """

    def reason(state: AgentState) -> dict[str, Any]:
        cfg = state["config"]
        system_prompt = build_system_prompt(cfg.game)
        context = build_context(state["history"])

        start = time.perf_counter()
        decision = llm.decide(
            image_png=state["frame_annotated"],
            system_prompt=system_prompt,
            context=context,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        entry = _history_entry(state["step"], decision, latency_ms, kind="reason")
        status = "done" if decision.done else "running"
        return {"decision": decision, "history": [entry], "status": status}

    return reason


def make_execute_node(
    executor: ActionExecutor, store: TraceStore | None = None
) -> Callable[[AgentState], dict[str, Any]]:
    """Crea el nodo `execute`: actúa sobre el SO y persiste la `TraceEntry` del ciclo.

    `wait`/`done` no actúan (`exec_status="skipped"`); cualquier excepción del ejecutor
    se captura como `"error"` para no abortar el grafo (el ciclo siguiente re-observa).
    Construye aquí la `TraceEntry` porque es el único punto donde se conoce `exec_status`;
    si hay `store`, guarda la miniatura y anexa la entrada al JSONL (diagrama §2, LG→TRACE).
    """

    def execute(state: AgentState) -> dict[str, Any]:
        decision = state["decision"]
        assert decision is not None  # garantizado: `reason` corre antes que `execute`
        action = decision.action

        if action.type in _NON_ACTING:
            exec_status = "skipped"
        else:
            try:
                executor.run(action)
                exec_status = "ok"
            except Exception:  # noqa: BLE001 — un fallo de acción no debe tumbar el bucle
                exec_status = "error"

        entry = _trace_entry(state, exec_status, store)
        return {"trace": [entry]}

    return execute


def n_verify(state: AgentState) -> dict[str, Any]:
    """Re-captura tras la acción y compara con el frame previo; mantiene `stuck_count`.

    Si la pantalla cambió respecto al frame de inicio de ciclo, reinicia `stuck_count`;
    si no, lo incrementa. Al superar el umbral, el grafo enruta a `recover` (ver
    `graph.build_graph`). Re-captura porque `AgentState` no guarda el frame anterior.
    """

    region = state["config"].capture.region
    post_frame = capture_region(region)
    if _frames_differ(state["frame"], post_frame):
        return {"stuck_count": 0}
    return {"stuck_count": state["stuck_count"] + 1}


def make_recover_node(llm: VisionLLM) -> Callable[[AgentState], dict[str, Any]]:
    """Crea el nodo `recover`: reflexión LLM bajo atasco que replantea la acción (§1).

    Usa el *prompt* de recuperación (empuja a un movimiento distinto) y **resetea
    `stuck_count` a 0**: es un intento nuevo, y sin el reset el sub-bucle
    `recover→execute→verify→recover` no incrementaría `step` y no terminaría nunca.
    """

    def recover(state: AgentState) -> dict[str, Any]:
        cfg = state["config"]
        system_prompt = build_recovery_prompt(cfg.game)
        context = build_recovery_context(
            state["history"], stuck_count=state["stuck_count"]
        )

        start = time.perf_counter()
        decision = llm.decide(
            image_png=state["frame_annotated"],
            system_prompt=system_prompt,
            context=context,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        entry = _history_entry(state["step"], decision, latency_ms, kind="recover")
        return {"decision": decision, "history": [entry], "stuck_count": 0}

    return recover


# --- Helpers internos (sin estado, testeables en aislamiento) ---------------------


def _history_entry(step, decision, latency_ms: int, *, kind: str) -> dict[str, Any]:
    """Entrada compacta de memoria de sesión a partir de una `AgentDecision`.

    Lleva la latencia del LLM para que `execute` la reutilice en la `TraceEntry` (la
    traza se construye tras actuar, pero la latencia se mide al razonar).
    """

    return {
        "step": step,
        "kind": kind,  # reason | recover
        "observation": decision.observation,
        "reasoning": decision.reasoning,
        "action": decision.action,
        "confidence": decision.confidence,
        "latency_ms": latency_ms,
    }


def _trace_entry(
    state: AgentState, exec_status: str, store: TraceStore | None
) -> TraceEntry:
    """Construye la `TraceEntry` del ciclo (§8) y, si hay `store`, la persiste.

    Toma la tripleta percibió/razonó/ejecutó de `state["decision"]`, el `exec_status`
    resuelto por `execute` y la latencia de la entrada de `history` del mismo ciclo.
    Con `store`, guarda la miniatura del frame anotado y obtiene su `thumbnail_path`
    canónico; sin `store` (tests del grafo en aislamiento) usa el nombre por paso.
    """

    decision = state["decision"]
    assert decision is not None
    step = state["step"]

    if store is not None:
        thumbnail_path = store.save_thumbnail(state["frame_annotated"], step)
    else:
        thumbnail_path = f"{step:04d}.png"

    entry = TraceEntry(
        step=step,
        ts=time.time(),
        thumbnail_path=thumbnail_path,
        observation=decision.observation,
        reasoning=decision.reasoning,
        action=decision.action,
        exec_status=exec_status,
        confidence=decision.confidence,
        provider=state["config"].llm.provider,
        latency_ms=_last_latency(state["history"]),
    )

    if store is not None:
        store.append(entry)
    return entry


def _last_latency(history: Sequence[Any]) -> int:
    """Latencia del LLM de la entrada de `history` más reciente (0 si no la hay)."""

    for entry in reversed(history):
        if isinstance(entry, dict) and "latency_ms" in entry:
            return int(entry["latency_ms"])
    return 0


def _frames_differ(before: bytes, after: bytes) -> bool:
    """¿Cambió la pantalla entre dos frames? (diferencia perceptual simple, §3).

    Reduce ambos a gris `_DIFF_RESIZE` y compara la diferencia media normalizada contra
    `_DIFF_THRESHOLD`. Sin dependencias extra (solo Pillow), no es visión por computador.
    """

    a = Image.open(io.BytesIO(before)).convert("L").resize(_DIFF_RESIZE)
    b = Image.open(io.BytesIO(after)).convert("L").resize(_DIFF_RESIZE)
    diff = ImageChops.difference(a, b)
    mean_abs = ImageStat.Stat(diff).mean[0] / 255.0
    return mean_abs > _DIFF_THRESHOLD
