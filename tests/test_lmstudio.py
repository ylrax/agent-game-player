"""Tests del adaptador LM Studio (Fase 2): construcción del mensaje y parseo.

Cliente OpenAI *mockeado* (sin red ni SSL reales): se parchea `lmstudio.OpenAI` para
que `__init__` no construya un cliente real, y se captura el `kwargs` de
`chat.completions.create` para verificar el mensaje multimodal (b64), el `json_schema`
forzado y el parseo a `AgentDecision`.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import pytest

from llm import lmstudio as lmstudio_mod
from llm.base import ActionType, AgentDecision
from llm.lmstudio import LMStudioVisionLLM

VALID_DECISION = {
    "observation": "Tablero con cuatro fichas.",
    "reasoning": "Mover a la izquierda fusiona dos fichas.",
    "action": {"type": "click", "x": 0.5, "y": 0.25},
    "confidence": 0.8,
    "done": False,
}


@pytest.fixture
def patched_openai(monkeypatch):
    """Parchea `OpenAI` para devolver un doble que registra `completions.create`."""

    captured: dict = {"content": json.dumps(VALID_DECISION), "init": {}}

    def create(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content=captured["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def fake_openai(**init_kwargs):
        captured["init"] = init_kwargs
        completions = SimpleNamespace(create=create)
        return SimpleNamespace(chat=SimpleNamespace(completions=completions))

    monkeypatch.setattr(lmstudio_mod, "OpenAI", fake_openai)
    return captured


def test_decide_builds_multimodal_message_and_parses(patched_openai) -> None:
    llm = LMStudioVisionLLM("http://localhost:1234/v1", "gemma-3-12b", temperature=0.1)

    image = b"\x89PNG\r\n\x1a\nfake-bytes"
    out = llm.decide(image_png=image, system_prompt="eres un agente", context="juega")

    # Parseo correcto contra el esquema común.
    assert isinstance(out, AgentDecision)
    assert out.action.type is ActionType.CLICK
    assert out.confidence == 0.8

    # base_url propagado al cliente.
    assert patched_openai["init"]["base_url"] == "http://localhost:1234/v1"

    # Modelo y temperatura propagados a la llamada.
    assert patched_openai["model"] == "gemma-3-12b"
    assert patched_openai["temperature"] == 0.1

    # Salida estructurada forzada con el schema de AgentDecision.
    rf = patched_openai["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "AgentDecision"
    assert rf["json_schema"]["schema"] == AgentDecision.model_json_schema()

    # Mensaje multimodal: system + user con texto e imagen b64 como data URI.
    system, user = patched_openai["messages"]
    assert system == {"role": "system", "content": "eres un agente"}
    text_part, image_part = user["content"]
    assert text_part == {"type": "text", "text": "juega"}
    expected_b64 = base64.b64encode(image).decode()
    assert image_part["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"


def test_decide_raises_on_invalid_json(patched_openai) -> None:
    patched_openai["content"] = '{"not": "a decision"}'
    llm = LMStudioVisionLLM(None, "gemma-3-12b")

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        llm.decide(image_png=b"x", system_prompt="s", context="c")
