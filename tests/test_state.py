"""Tests de contrato de la configuración por juego (§9, Fase 1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agent.state import (
    CaptureConfig,
    GameConfig,
    LLMConfig,
    RunConfig,
    load_game_config,
)

FIXTURE = Path(__file__).parent / "fixtures" / "example_game.yaml"


def test_load_game_config_produces_expected_configs() -> None:
    cfg = load_game_config(FIXTURE)

    assert isinstance(cfg, GameConfig)
    assert cfg.game.name == "Juego de prueba"
    assert cfg.game.mechanics == [
        "Las flechas mueven las fichas.",
        "Dos fichas iguales se fusionan.",
    ]

    assert isinstance(cfg.capture, CaptureConfig)
    assert (cfg.capture.region.left, cfg.capture.region.top) == (700, 300)
    assert (cfg.capture.region.width, cfg.capture.region.height) == (500, 500)
    assert (cfg.capture.grid.cols, cfg.capture.grid.rows) == (8, 8)
    assert cfg.capture.interval_s == 1.5

    assert isinstance(cfg.llm, LLMConfig)
    assert cfg.llm.provider == "lmstudio"
    assert cfg.llm.model == "gemma-3-12b"
    assert cfg.llm.base_url == "http://localhost:1234/v1"
    assert cfg.llm.temperature == 0.2

    assert isinstance(cfg.run, RunConfig)
    assert cfg.run.mode == "auto"
    assert cfg.run.max_steps == 300
    assert cfg.run.stuck_threshold == 4


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LLMConfig(provider="ollama", model="x")


def test_unknown_key_is_rejected_strictly() -> None:
    with pytest.raises(ValidationError):
        RunConfig(mode="auto", max_steps=10, stuck_threshold=2, extra="nope")


def test_missing_block_is_rejected() -> None:
    incomplete = {"game": {}, "capture": {}, "llm": {}}  # falta run y campos
    with pytest.raises(ValidationError):
        GameConfig.model_validate(incomplete)


def test_non_positive_dimensions_are_rejected() -> None:
    with pytest.raises(ValidationError):
        CaptureConfig(
            region={"left": 0, "top": 0, "width": 0, "height": 100},
            grid={"cols": 8, "rows": 8},
            interval_s=1.0,
        )
