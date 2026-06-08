"""Tests de contrato del esquema de salida del LLM (§5, Fase 1)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from llm.base import Action, ActionType, AgentDecision, VisionLLM

VALID_DECISION = {
    "observation": "Tablero con cuatro fichas.",
    "reasoning": "Mover hacia la izquierda fusiona dos fichas.",
    "action": {"type": "click", "x": 0.5, "y": 0.25},
    "confidence": 0.8,
    "done": False,
}


def test_agent_decision_parses_valid_json() -> None:
    dec = AgentDecision.model_validate_json(json.dumps(VALID_DECISION))
    assert dec.action.type is ActionType.CLICK
    assert dec.action.x == 0.5
    assert dec.confidence == 0.8
    assert dec.done is False


def test_done_defaults_to_false() -> None:
    payload = {**VALID_DECISION}
    del payload["done"]
    assert AgentDecision.model_validate(payload).done is False


@pytest.mark.parametrize("field", ["x", "y", "x2", "y2"])
@pytest.mark.parametrize("bad_value", [-0.01, 1.5])
def test_coords_out_of_unit_range_are_rejected(field: str, bad_value: float) -> None:
    with pytest.raises(ValidationError):
        Action(type=ActionType.CLICK, **{field: bad_value})


@pytest.mark.parametrize("bad_value", [-0.1, 1.01, 2.0])
def test_confidence_out_of_range_is_rejected(bad_value: float) -> None:
    payload = {**VALID_DECISION, "confidence": bad_value}
    with pytest.raises(ValidationError):
        AgentDecision.model_validate(payload)


def test_invalid_action_type_is_rejected() -> None:
    payload = {**VALID_DECISION, "action": {"type": "teleport", "x": 0.5, "y": 0.5}}
    with pytest.raises(ValidationError):
        AgentDecision.model_validate(payload)


def test_wait_and_done_actions_need_no_coords() -> None:
    assert Action(type=ActionType.WAIT).x is None
    assert Action(type=ActionType.DONE).keys is None


def test_model_json_schema_round_trips() -> None:
    """Los adaptadores consumen este schema (LM Studio json_schema / Gemini)."""
    schema = AgentDecision.model_json_schema()
    assert schema["type"] == "object"
    assert set(schema["required"]) >= {"observation", "reasoning", "action", "confidence"}
    # El schema es serializable y re-parseable como JSON puro.
    assert json.loads(json.dumps(schema)) == schema


def test_fake_satisfies_vision_llm_protocol() -> None:
    class FakeLLM:
        def decide(self, *, image_png, system_prompt, context) -> AgentDecision:
            return AgentDecision.model_validate(VALID_DECISION)

    fake: VisionLLM = FakeLLM()
    assert isinstance(fake, VisionLLM)
    out = fake.decide(image_png=b"", system_prompt="s", context="c")
    assert isinstance(out, AgentDecision)
