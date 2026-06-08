"""Test de integración de las plantillas reales en `configs/` (Fase 8, §9).

A diferencia de `test_state.py` (que usa un fixture sintético), esto verifica que
las configs *publicadas* del repo cargan y validan contra los contratos congelados
de la Fase 1. Si un cambio de contrato rompe una plantilla real, salta aquí.
"""

from __future__ import annotations

from pathlib import Path

from agent.state import GameConfig, load_game_config

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_2048_config_loads_against_contracts() -> None:
    cfg = load_game_config(CONFIGS_DIR / "2048.yaml")

    assert isinstance(cfg, GameConfig)
    assert cfg.game.name == "2048"
    assert cfg.game.objective
    assert cfg.game.mechanics and cfg.game.rules
    assert cfg.game.win_condition and cfg.game.lose_condition

    # región de captura en píxeles, dimensiones positivas (validadas por el contrato)
    assert cfg.capture.region.width > 0 and cfg.capture.region.height > 0
    assert cfg.capture.grid.cols > 0 and cfg.capture.grid.rows > 0
    assert cfg.capture.interval_s > 0

    # proveedor soportado por la fábrica; lmstudio necesita base_url
    assert cfg.llm.provider in ("lmstudio", "gemini")
    if cfg.llm.provider == "lmstudio":
        assert cfg.llm.base_url

    assert cfg.run.mode in ("auto", "step")
    assert cfg.run.max_steps > 0
