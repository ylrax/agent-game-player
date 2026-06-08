"""Tests del adaptador Gemini (Fase 2): construcción del contenido y parseo.

SDK `google.genai` *mockeado* (sin red real): se parchea `genai.Client` para que no
construya un cliente real ni exija credenciales, y se captura el `kwargs` de
`generate_content` para verificar el `Part.from_bytes`, el `response_schema` y el
parseo a `AgentDecision`.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llm import gemini as gemini_mod
from llm.base import ActionType, AgentDecision
from llm.gemini import GeminiVisionLLM

VALID_DECISION = {
    "observation": "Tablero con cuatro fichas.",
    "reasoning": "Mover a la izquierda fusiona dos fichas.",
    "action": {"type": "key", "keys": ["left"]},
    "confidence": 0.7,
    "done": False,
}


@pytest.fixture
def patched_client(monkeypatch):
    """Parchea `genai.Client` para devolver un doble que registra `generate_content`."""

    captured: dict = {"text": json.dumps(VALID_DECISION)}

    def generate_content(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(text=captured["text"])

    fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **kw: fake)
    return captured


def test_decide_builds_contents_and_parses(patched_client) -> None:
    llm = GeminiVisionLLM("gemini-2.5-flash", "secret-key", temperature=0.3)
    image = b"\x89PNG\r\n\x1a\nfake"
    out = llm.decide(image_png=image, system_prompt="eres un agente", context="juega")

    # Parseo correcto contra el esquema común.
    assert isinstance(out, AgentDecision)
    assert out.action.type is ActionType.KEY
    assert out.action.keys == ["left"]

    assert patched_client["model"] == "gemini-2.5-flash"

    # contents = [context, Part con los bytes de la imagen].
    context, part = patched_client["contents"]
    assert context == "juega"
    assert part.inline_data.data == image
    assert part.inline_data.mime_type == "image/png"

    # config: system prompt, temperatura y salida estructurada con el esquema común.
    config = patched_client["config"]
    assert config.system_instruction == "eres un agente"
    assert config.temperature == 0.3
    assert config.response_mime_type == "application/json"
    assert config.response_schema is AgentDecision


def test_decide_raises_on_invalid_json(patched_client) -> None:
    patched_client["text"] = '{"missing": "fields"}'
    llm = GeminiVisionLLM("gemini-2.5-flash", "secret-key")

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        llm.decide(image_png=b"x", system_prompt="s", context="c")
