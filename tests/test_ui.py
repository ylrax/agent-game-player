"""Tests del cliente fino Streamlit (Fase 7).

Streamlit no se presta a tests de UI unitarios (la verificación funcional es de humo,
ver plan), pero sí se puede blindar lo que sí es comprobable y barato:

1. **La regla dura de la fase**: `ui/streamlit_app.py` NO importa nada de `agent/`,
   `osio/` ni `llm/`. Es cliente fino: solo habla con la API por HTTP. Se verifica por
   AST sin ejecutar la app (importar el módulo no dispara la UI: `main()` está guardado
   bajo `if __name__ == "__main__"`).
2. **El contrato HTTP** de las funciones del cliente: construyen la URL/método/cuerpo
   correctos contra los endpoints `/session/*` (§6) y traducen los errores a `ApiError`.
   Se mockea el transporte con `respx`; no hay API, ni grafo, ni pantalla reales.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
import pytest
import respx

from ui import streamlit_app as app

_FORBIDDEN_TOP_LEVEL = {"agent", "osio", "llm"}
_API_URL = "http://testserver"


# --- 1. Regla dura: cliente fino (sin dominio del agente) --------------------------


def _imported_top_levels(source: str) -> set[str]:
    """Paquetes de primer nivel importados por el módulo (vía AST, sin ejecutarlo)."""

    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_streamlit_app_no_importa_modulos_del_agente() -> None:
    source = Path(app.__file__).read_text(encoding="utf-8")
    offending = _imported_top_levels(source) & _FORBIDDEN_TOP_LEVEL
    assert not offending, (
        f"La UI debe ser cliente fino: importa {offending}, prohibido por CLAUDE.md."
    )


# --- 2. Contrato HTTP de las funciones del cliente ---------------------------------


@respx.mock
def test_api_start_envia_config_inline_y_session_id() -> None:
    route = respx.post(f"{_API_URL}/session/start").mock(
        return_value=httpx.Response(200, json={"session_id": "s1", "status": "running"})
    )
    config = {"game": {"name": "2048"}}

    out = app.api_start(_API_URL, config=config, session_id="s1")

    assert out == {"session_id": "s1", "status": "running"}
    assert route.calls.last.request.method == "POST"
    sent = json.loads(route.calls.last.request.content)
    assert sent == {"config": config, "session_id": "s1"}


@respx.mock
def test_api_start_omite_session_id_vacio() -> None:
    route = respx.post(f"{_API_URL}/session/start").mock(
        return_value=httpx.Response(200, json={"session_id": "auto", "status": "running"})
    )

    app.api_start(_API_URL, config={"game": {}}, session_id=None)

    sent = json.loads(route.calls.last.request.content)
    assert "session_id" not in sent


@respx.mock
@pytest.mark.parametrize("action", ["pause", "resume", "step", "stop"])
def test_api_control_pega_al_endpoint_correcto(action: str) -> None:
    route = respx.post(f"{_API_URL}/session/{action}").mock(
        return_value=httpx.Response(200, json={"session_id": "s1", "status": "paused"})
    )

    app.api_control(_API_URL, action, "s1")

    sent = json.loads(route.calls.last.request.content)
    assert sent == {"session_id": "s1"}


@respx.mock
@pytest.mark.parametrize("accepted", [True, False])
def test_api_approve_propaga_accepted(accepted: bool) -> None:
    route = respx.post(f"{_API_URL}/session/approve").mock(
        return_value=httpx.Response(200, json={"session_id": "s1", "status": "running"})
    )

    app.api_approve(_API_URL, "s1", accepted=accepted)

    sent = json.loads(route.calls.last.request.content)
    assert sent == {"session_id": "s1", "accepted": accepted}


@respx.mock
def test_api_state_usa_get_con_query() -> None:
    route = respx.get(f"{_API_URL}/session/state").mock(
        return_value=httpx.Response(200, json={"session_id": "s1", "status": "done"})
    )

    out = app.api_state(_API_URL, "s1")

    assert out["status"] == "done"
    assert route.calls.last.request.url.params["session_id"] == "s1"


@respx.mock
def test_api_trace_pagina_con_offset_y_limit() -> None:
    route = respx.get(f"{_API_URL}/session/trace").mock(
        return_value=httpx.Response(
            200, json={"session_id": "s1", "total": 5, "offset": 2, "entries": []}
        )
    )

    out = app.api_trace(_API_URL, "s1", offset=2, limit=3)

    assert out["offset"] == 2
    params = route.calls.last.request.url.params
    assert params["offset"] == "2"
    assert params["limit"] == "3"


@respx.mock
def test_error_http_se_traduce_a_apierror_con_detail() -> None:
    respx.get(f"{_API_URL}/session/state").mock(
        return_value=httpx.Response(404, json={"detail": "Sesión no encontrada: s1"})
    )

    with pytest.raises(app.ApiError, match="404.*no encontrada"):
        app.api_state(_API_URL, "s1")


@respx.mock
def test_error_de_transporte_se_traduce_a_apierror() -> None:
    respx.get(f"{_API_URL}/session/state").mock(
        side_effect=httpx.ConnectError("connection refused")
    )

    with pytest.raises(app.ApiError, match="No se pudo contactar"):
        app.api_state(_API_URL, "s1")


# --- 3. Helper de miniaturas (lectura de disco, mismo host que la API) -------------


def test_resolve_thumbnail_directo_y_override(tmp_path: Path) -> None:
    nested = tmp_path / "sess"
    nested.mkdir()
    thumb = nested / "0003.png"
    thumb.write_bytes(b"png")

    # Ruta directa existente.
    assert app._resolve_thumbnail(str(thumb), None) == thumb
    # Inexistente sin override → None.
    assert app._resolve_thumbnail("no/existe/0003.png", None) is None
    # Reubicada por override (se usa el basename).
    assert app._resolve_thumbnail("otra/raiz/0003.png", str(nested)) == thumb
