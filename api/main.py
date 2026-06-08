"""FastAPI: superficie de control REST del agente (Fase 6, §6).

Expone los endpoints `/session/*` del spec sobre el `SessionManager` de `api.session`:
arrancar/pausar/reanudar/paso/aprobar/abortar y leer estado y traza. La API **aloja** el
bucle (en hilos de fondo gestionados por el manager); Streamlit (Fase 7) será un cliente
fino que solo llama aquí y pinta (regla dura de CLAUDE.md).

El `SessionManager` se inyecta vía `Depends(get_manager)` para que los tests lo
sustituyan por uno con el grafo *stubbeado* (`app.dependency_overrides[get_manager]`),
sin pantalla ni LLM reales.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from agent.state import GameConfig, load_game_config
from llm.base import AgentDecision
from tracing.store import TraceEntry

from api.session import (
    SessionExists,
    SessionManager,
    SessionNotFound,
)

# Manager único del proceso: aloja todas las sesiones y sus hilos. Inyectado vía
# `get_manager` para poder reemplazarlo por un doble en los tests.
_manager = SessionManager()


def get_manager() -> SessionManager:
    """Dependencia FastAPI: el `SessionManager` del proceso (sobreescribible en tests)."""

    return _manager


@asynccontextmanager
async def _lifespan(app: FastAPI):
    yield
    # Al apagar la API, abortar y descartar las sesiones vivas (cierra los hilos).
    get_manager().stop_all()


app = FastAPI(title="Agente de juegos — host del agente", lifespan=_lifespan)


# --- Esquemas de petición/respuesta ------------------------------------------------


class StartRequest(BaseModel):
    """Arranque de sesión: config en línea (la envía la UI) o ruta a un YAML (§9)."""

    config: GameConfig | None = None
    config_path: str | None = None
    session_id: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "StartRequest":
        if (self.config is None) == (self.config_path is None):
            raise ValueError("Indica exactamente uno: `config` o `config_path`.")
        return self

    def resolve_config(self) -> GameConfig:
        """Resuelve el `GameConfig` efectivo (carga el YAML si vino por ruta)."""

        if self.config is not None:
            return self.config
        assert self.config_path is not None
        return load_game_config(self.config_path)


class SessionRef(BaseModel):
    """Referencia a una sesión por `session_id` (cuerpo de los controles POST)."""

    session_id: str


class ApproveRequest(BaseModel):
    """Aprobación/rechazo de la acción pendiente del modo paso a paso (§4)."""

    session_id: str
    accepted: bool = True


class StateResponse(BaseModel):
    """Estado actual de la sesión + última decisión (`/session/state`, §6)."""

    session_id: str
    status: str
    step: int
    stuck_count: int
    awaiting_approval: bool
    decision: AgentDecision | None = None
    error: str | None = None


class StartResponse(BaseModel):
    """Resultado de `/session/start`: el `session_id` asignado y el estado inicial."""

    session_id: str
    status: str


class TraceResponse(BaseModel):
    """Página de entradas de traza (`/session/trace`, §8)."""

    session_id: str
    total: int
    offset: int
    entries: list[TraceEntry]


# --- Endpoints ---------------------------------------------------------------------


@app.post("/session/start", response_model=StartResponse)
def start_session(
    req: StartRequest, manager: SessionManager = Depends(get_manager)
) -> StartResponse:
    """Carga la config, compila el grafo y lanza el bucle de fondo (§6)."""

    try:
        session = manager.start(req.resolve_config(), session_id=req.session_id)
    except SessionExists as exc:
        raise HTTPException(status_code=409, detail=f"Sesión ya activa: {exc}") from exc
    return StartResponse(session_id=session.session_id, status=session.status)


@app.post("/session/pause", response_model=StateResponse)
def pause_session(
    ref: SessionRef, manager: SessionManager = Depends(get_manager)
) -> StateResponse:
    session = _lookup(manager, ref.session_id)
    session.pause()
    return _state_response(session)


@app.post("/session/resume", response_model=StateResponse)
def resume_session(
    ref: SessionRef, manager: SessionManager = Depends(get_manager)
) -> StateResponse:
    session = _lookup(manager, ref.session_id)
    session.resume()
    return _state_response(session)


@app.post("/session/step", response_model=StateResponse)
def step_session(
    ref: SessionRef, manager: SessionManager = Depends(get_manager)
) -> StateResponse:
    """Avanza un ciclo en modo paso a paso (libera la acción pendiente)."""

    session = _lookup(manager, ref.session_id)
    session.step()
    return _state_response(session)


@app.post("/session/approve", response_model=StateResponse)
def approve_session(
    req: ApproveRequest, manager: SessionManager = Depends(get_manager)
) -> StateResponse:
    """Aprueba (ejecuta) o rechaza (salta) la acción pendiente del modo paso a paso."""

    session = _lookup(manager, req.session_id)
    session.approve(accepted=req.accepted)
    return _state_response(session)


@app.post("/session/stop", response_model=StateResponse)
def stop_session(
    ref: SessionRef, manager: SessionManager = Depends(get_manager)
) -> StateResponse:
    """Aborta el bucle y descarta la sesión (independencia entre sesiones, §7)."""

    session = _lookup(manager, ref.session_id)
    manager.stop(ref.session_id)
    return _state_response(session)


@app.get("/session/state", response_model=StateResponse)
def get_state(
    session_id: str, manager: SessionManager = Depends(get_manager)
) -> StateResponse:
    """Estado actual + última decisión de la sesión."""

    return _state_response(_lookup(manager, session_id))


@app.get("/session/trace", response_model=TraceResponse)
def get_trace(
    session_id: str,
    offset: int = 0,
    limit: int | None = None,
    manager: SessionManager = Depends(get_manager),
) -> TraceResponse:
    """Entradas de traza paginadas (las consume el visor de la UI)."""

    session = _lookup(manager, session_id)
    return TraceResponse(**session.trace(offset=offset, limit=limit))


# --- Helpers internos --------------------------------------------------------------


def _lookup(manager: SessionManager, session_id: str):
    """Resuelve la sesión o devuelve 404 si no existe (descartada o nunca creada)."""

    try:
        return manager.get(session_id)
    except SessionNotFound as exc:
        raise HTTPException(
            status_code=404, detail=f"Sesión no encontrada: {session_id}"
        ) from exc


def _state_response(session) -> StateResponse:
    return StateResponse(**session.state())
