"""UI Streamlit: cliente fino de control y monitorización (Fase 7).

Regla dura de CLAUDE.md: **el bucle del agente vive en FastAPI, nunca en Streamlit**.
Este módulo es un cliente *fino*: edita la configuración y la envía a `/session/start`,
acciona los controles (pausar/reanudar/paso/aprobar/rechazar/abortar) y **pinta** el
estado y la traza leyendo `/session/state` y `/session/trace`. **Cero lógica de agente.**

Acoplamientos permitidos (y solo estos):

- `httpx` — cliente HTTP contra los endpoints `/session/*` de la API. Es la única
  vía de comunicación con el agente; la UI no conoce el grafo, ni el LLM, ni el ejecutor.
- `yaml` — parsea la plantilla (§9) que el usuario edita antes de mandarla como `config`.
  La **validación** del esquema sigue siendo del servidor (Pydantic en `/session/start`).
- `PIL`/`pathlib` — solo para *mostrar* la miniatura del frame anotado que la traza
  referencia en disco (lectura de un PNG, no visión por computador).

Prohibido (y verificado en `tests/test_ui.py`): importar nada de `agent/`, `osio/` o
`llm/`. Si la UI necesitara un dato del dominio, lo pide a la API; no lo recalcula.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import streamlit as st
import yaml

# --- Constantes de presentación ----------------------------------------------------

#: URL base por defecto de la API (host del agente). Sobrescribible en la barra lateral.
_DEFAULT_API_URL = "http://localhost:8000"

#: Tiempo de espera de las llamadas HTTP a la API. La API responde rápido a los
#: controles (no bloquea en el bucle, que vive en hilos de fondo), así que un timeout
#: corto basta y evita colgar la UI si la API no está levantada.
_HTTP_TIMEOUT = 10.0

#: Estados de sesión que la API expone (espejo de `api.session.Status`, no se importa
#: para no acoplar la UI al backend: aquí solo sirven para colorear el indicador).
_STATUS_BADGE = {
    "running": "🟢",
    "paused": "⏸️",
    "awaiting_approval": "✋",
    "done": "🏁",
    "error": "🛑",
    "stopped": "⏹️",
}

#: Plantilla de partida de ejemplo precargada en el editor. Es solo texto inicial
#: para el usuario; el contenido real lo valida la API al arrancar la sesión.
_DEFAULT_CONFIG_YAML = """\
game:
  name: "2048"
  description: "Puzzle en cuadricula 4x4; fichas con potencias de 2."
  objective: "Combinar fichas hasta alcanzar la ficha 2048."
  mechanics:
    - "Las flechas mueven todas las fichas en una direccion."
    - "Dos fichas iguales adyacentes se fusionan en una del doble."
  rules:
    - "Tras cada movimiento aparece una ficha nueva (2 o 4)."
  win_condition:  "Aparece una ficha 2048."
  lose_condition: "Tablero lleno sin fusiones posibles."

capture:
  region:   { left: 700, top: 300, width: 500, height: 500 }
  grid:     { cols: 8, rows: 8 }
  interval_s: 1.5

llm:
  provider: lmstudio
  model: "gemma-3-12b"
  base_url: "http://localhost:1234/v1"
  temperature: 0.2

run:
  mode: auto
  max_steps: 300
  stuck_threshold: 4
"""


# --- Cliente de la API (única vía de comunicación con el agente) --------------------


class ApiError(RuntimeError):
    """Fallo al hablar con la API (red caída o respuesta de error). Se pinta en la UI."""


def _request(method: str, path: str, *, api_url: str, **kwargs: Any) -> dict[str, Any]:
    """Llama a un endpoint `/session/*` y devuelve el JSON, o levanta `ApiError`.

    Centraliza el manejo de errores de transporte (API no levantada) y de estado HTTP
    (404 sesión inexistente, 409 sesión duplicada, 422 config inválida) en un mensaje
    legible para mostrar con `st.error`. La UI nunca interpreta el dominio: solo relata.
    """

    url = f"{api_url.rstrip('/')}{path}"
    try:
        resp = httpx.request(method, url, timeout=_HTTP_TIMEOUT, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(f"No se pudo contactar con la API en {url}: {exc}") from exc

    if resp.is_error:
        detail = _error_detail(resp)
        raise ApiError(f"La API respondió {resp.status_code}: {detail}")
    return resp.json()


def _error_detail(resp: httpx.Response) -> str:
    """Extrae el `detail` de un error de FastAPI (o el texto crudo si no es JSON)."""

    try:
        body = resp.json()
    except ValueError:
        return resp.text or resp.reason_phrase
    detail = body.get("detail", body) if isinstance(body, dict) else body
    return str(detail)


def api_start(api_url: str, *, config: dict, session_id: str | None) -> dict[str, Any]:
    """`POST /session/start` con la config en línea editada por el usuario."""

    payload: dict[str, Any] = {"config": config}
    if session_id:
        payload["session_id"] = session_id
    return _request("POST", "/session/start", api_url=api_url, json=payload)


def api_control(api_url: str, action: str, session_id: str) -> dict[str, Any]:
    """`POST /session/{pause|resume|step|stop}` para la sesión dada."""

    return _request(
        "POST", f"/session/{action}", api_url=api_url, json={"session_id": session_id}
    )


def api_approve(api_url: str, session_id: str, *, accepted: bool) -> dict[str, Any]:
    """`POST /session/approve`: ejecuta (`accepted`) o salta la acción pendiente."""

    return _request(
        "POST",
        "/session/approve",
        api_url=api_url,
        json={"session_id": session_id, "accepted": accepted},
    )


def api_state(api_url: str, session_id: str) -> dict[str, Any]:
    """`GET /session/state`: estado actual + última decisión."""

    return _request(
        "GET", "/session/state", api_url=api_url, params={"session_id": session_id}
    )


def api_trace(
    api_url: str, session_id: str, *, offset: int = 0, limit: int | None = None
) -> dict[str, Any]:
    """`GET /session/trace`: página de entradas de traza."""

    params: dict[str, Any] = {"session_id": session_id, "offset": offset}
    if limit is not None:
        params["limit"] = limit
    return _request("GET", "/session/trace", api_url=api_url, params=params)


# --- Render: editor de configuración + controles (barra lateral) --------------------


def _sidebar() -> tuple[str, float | None]:
    """Pinta la barra lateral (conexión + editor de config + controles).

    Devuelve `(api_url, refresh_interval)`: la URL de la API y el periodo de
    auto-refresco del panel de monitorización (`None` si está desactivado).
    """

    st.sidebar.title("⚙️ Control de sesión")

    api_url = st.sidebar.text_input("API del agente", value=_DEFAULT_API_URL)

    st.sidebar.caption(
        "El bucle vive en la API (FastAPI). Esta UI solo llama y pinta."
    )

    _config_editor(api_url)
    _controls(api_url)

    st.sidebar.divider()
    auto = st.sidebar.checkbox("Auto-refrescar monitorización", value=True)
    interval = st.sidebar.slider(
        "Intervalo (s)", min_value=1, max_value=10, value=2, disabled=not auto
    )
    return api_url, (float(interval) if auto else None)


def _config_editor(api_url: str) -> None:
    """Editor de la plantilla del juego que se envía a `/session/start`."""

    st.sidebar.subheader("Nueva sesión")
    config_text = st.sidebar.text_area(
        "Configuración (YAML)",
        value=_DEFAULT_CONFIG_YAML,
        height=320,
    )
    session_id = st.sidebar.text_input(
        "session_id (opcional)",
        value="",
        help="Si se deja vacío, la API asigna uno automáticamente.",
    )

    if st.sidebar.button("▶️ Iniciar sesión", width="stretch"):
        try:
            config = yaml.safe_load(config_text)
        except yaml.YAMLError as exc:
            st.sidebar.error(f"YAML inválido: {exc}")
            return
        if not isinstance(config, dict):
            st.sidebar.error("La configuración debe ser un mapeo YAML.")
            return
        _run_api_call(
            lambda: api_start(api_url, config=config, session_id=session_id or None),
            on_success=lambda data: _on_session_started(data),
        )


def _on_session_started(data: dict[str, Any]) -> None:
    """Guarda el `session_id` devuelto por la API como sesión activa de la UI."""

    st.session_state["session_id"] = data["session_id"]
    st.sidebar.success(f"Sesión iniciada: {data['session_id']} ({data['status']})")


def _controls(api_url: str) -> None:
    """Botones de control de la sesión activa (todos delegan en la API, §6)."""

    st.sidebar.subheader("Sesión activa")
    session_id = st.session_state.get("session_id")
    if not session_id:
        st.sidebar.info("No hay sesión activa. Inicia una arriba.")
        return

    st.sidebar.code(session_id, language=None)

    col1, col2 = st.sidebar.columns(2)
    if col1.button("⏸️ Pausar", width="stretch"):
        _run_api_call(lambda: api_control(api_url, "pause", session_id))
    if col2.button("▶️ Reanudar", width="stretch"):
        _run_api_call(lambda: api_control(api_url, "resume", session_id))

    col3, col4 = st.sidebar.columns(2)
    if col3.button("✅ Aprobar", width="stretch", help="Modo paso a paso"):
        _run_api_call(lambda: api_approve(api_url, session_id, accepted=True))
    if col4.button("⛔ Rechazar", width="stretch", help="Modo paso a paso"):
        _run_api_call(lambda: api_approve(api_url, session_id, accepted=False))

    col5, col6 = st.sidebar.columns(2)
    if col5.button("⏭️ Paso", width="stretch", help="Avanza un ciclo"):
        _run_api_call(lambda: api_control(api_url, "step", session_id))
    if col6.button("🛑 Abortar", width="stretch", type="primary"):
        _run_api_call(
            lambda: api_control(api_url, "stop", session_id),
            on_success=lambda _data: st.session_state.pop("session_id", None),
        )


def _run_api_call(call, *, on_success=None) -> None:
    """Ejecuta una llamada a la API y traduce el resultado/fallo a feedback de la UI."""

    try:
        data = call()
    except ApiError as exc:
        st.sidebar.error(str(exc))
        return
    if on_success is not None:
        on_success(data)


# --- Render: monitorización (panel principal) ---------------------------------------


def _render_action(action: dict[str, Any] | None) -> None:
    """Pinta una `Action` (tipo + coordenadas/teclas) de forma compacta."""

    if not action:
        st.write("—")
        return
    parts = [f"**{action.get('type', '?')}**"]
    if action.get("x") is not None:
        parts.append(f"({action['x']:.3f}, {action['y']:.3f})")
    if action.get("x2") is not None:
        parts.append(f"→ ({action['x2']:.3f}, {action['y2']:.3f})")
    if action.get("keys"):
        parts.append(f"teclas={action['keys']}")
    st.markdown(" ".join(parts))


def _render_state(state: dict[str, Any]) -> None:
    """Cabecera de estado + última decisión (`/session/state`)."""

    status = state.get("status", "?")
    badge = _STATUS_BADGE.get(status, "❔")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estado", f"{badge} {status}")
    c2.metric("Paso", state.get("step", 0))
    c3.metric("Atasco", state.get("stuck_count", 0))
    c4.metric("Espera aprobación", "Sí" if state.get("awaiting_approval") else "No")

    if state.get("error"):
        st.error(f"Error de la sesión: {state['error']}")

    if state.get("awaiting_approval"):
        st.warning(
            "Modo paso a paso: hay una acción pendiente de aprobación. "
            "Usa **Aprobar** / **Rechazar** en la barra lateral."
        )

    decision = state.get("decision")
    st.subheader("Última decisión")
    if not decision:
        st.info("Aún no hay decisión (la sesión arranca o no ha razonado todavía).")
        return

    st.markdown(f"**Observación:** {decision.get('observation', '')}")
    st.markdown(f"**Razonamiento:** {decision.get('reasoning', '')}")
    cols = st.columns([2, 1, 1])
    with cols[0]:
        st.caption("Acción")
        _render_action(decision.get("action"))
    cols[1].metric("Confianza", f"{decision.get('confidence', 0):.2f}")
    cols[2].metric("Done", "Sí" if decision.get("done") else "No")


def _resolve_thumbnail(thumbnail_path: str, base_override: str | None) -> Path | None:
    """Resuelve la ruta de la miniatura en disco (mismo host que la API, §2).

    La traza guarda una ruta relativa al *root* del almacén (p. ej.
    `traces/<sid>/0003.png`). Si la UI corre desde otro directorio, `base_override`
    permite reubicar ese *root*. Devuelve `None` si no se encuentra el fichero.
    """

    direct = Path(thumbnail_path)
    if direct.exists():
        return direct
    if base_override:
        candidate = Path(base_override) / Path(thumbnail_path).name
        if candidate.exists():
            return candidate
    return None


def _render_trace(api_url: str, session_id: str) -> None:
    """Visor de traza con miniaturas (`/session/trace`, §8)."""

    st.subheader("Traza")
    cols = st.columns([1, 1, 2])
    page_size = cols[0].number_input("Por página", 1, 100, 10)
    offset = cols[1].number_input("Offset", 0, step=int(page_size))
    base_override = cols[2].text_input(
        "Raíz de miniaturas (opcional)",
        value="",
        help="Solo si la UI no corre desde el directorio de la API.",
    )

    try:
        data = api_trace(
            api_url, session_id, offset=int(offset), limit=int(page_size)
        )
    except ApiError as exc:
        st.error(str(exc))
        return

    entries = data.get("entries", [])
    st.caption(
        f"{len(entries)} entradas mostradas · total {data.get('total', 0)} "
        f"(offset {data.get('offset', 0)})"
    )
    if not entries:
        st.info("Sin entradas de traza todavía.")
        return

    for entry in entries:
        with st.container(border=True):
            img_col, txt_col = st.columns([1, 3])
            with img_col:
                thumb = _resolve_thumbnail(
                    entry.get("thumbnail_path", ""), base_override or None
                )
                if thumb is not None:
                    st.image(str(thumb), width="stretch")
                else:
                    st.caption(f"(miniatura no hallada: {entry.get('thumbnail_path')})")
            with txt_col:
                st.markdown(
                    f"**Paso {entry.get('step')}** · `{entry.get('exec_status')}` · "
                    f"{entry.get('provider')} · {entry.get('latency_ms')} ms · "
                    f"conf {entry.get('confidence', 0):.2f}"
                )
                st.markdown(f"**Observación:** {entry.get('observation', '')}")
                st.markdown(f"**Razonamiento:** {entry.get('reasoning', '')}")
                _render_action(entry.get("action"))


def _monitor(api_url: str) -> None:
    """Panel de monitorización: estado + traza de la sesión activa."""

    session_id = st.session_state.get("session_id")
    if not session_id:
        st.info(
            "Inicia una sesión desde la barra lateral para ver estado y traza aquí."
        )
        return

    try:
        state = api_state(api_url, session_id)
    except ApiError as exc:
        st.error(str(exc))
        return

    _render_state(state)
    st.divider()
    _render_trace(api_url, session_id)


def main() -> None:
    """Punto de entrada de la app Streamlit (cliente fino de la API)."""

    st.set_page_config(page_title="Agente de juegos — panel", layout="wide")
    st.title("🎮 Agente autónomo de juegos — panel de control")

    api_url, refresh_interval = _sidebar()

    # El panel de monitorización se auto-refresca como *fragment* para no recargar la
    # barra lateral (ni perder el foco de los controles) en cada *poll* a la API.
    @st.fragment(run_every=refresh_interval)
    def _live() -> None:
        _monitor(api_url)

    _live()


if __name__ == "__main__":
    main()
