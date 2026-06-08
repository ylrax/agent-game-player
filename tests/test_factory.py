"""Tests de la fábrica `build_llm` (Fase 2, §5).

Parchea las clases adaptadoras en el módulo de la fábrica (para no construir clientes
SDK reales) y verifica: selección por `provider`, propagación de parámetros, envoltura
en `RetryingVisionLLM` y rechazo de proveedores no soportados.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.state import LLMConfig
from llm import factory
from llm.retry import RetryingVisionLLM


@pytest.fixture
def spy_adapters(monkeypatch):
    """Sustituye los adaptadores por espías que registran sus argumentos."""

    calls: dict = {}

    def fake_lmstudio(base_url, model, *, temperature):
        calls["lmstudio"] = {
            "base_url": base_url,
            "model": model,
            "temperature": temperature,
        }
        return SimpleNamespace(kind="lmstudio")

    def fake_gemini(model, api_key, *, temperature):
        calls["gemini"] = {
            "model": model,
            "api_key": api_key,
            "temperature": temperature,
        }
        return SimpleNamespace(kind="gemini")

    monkeypatch.setattr(factory, "LMStudioVisionLLM", fake_lmstudio)
    monkeypatch.setattr(factory, "GeminiVisionLLM", fake_gemini)
    return calls


def test_build_lmstudio_wraps_in_retry(spy_adapters) -> None:
    cfg = LLMConfig(
        provider="lmstudio",
        model="gemma-3-12b",
        base_url="http://localhost:1234/v1",
        temperature=0.1,
    )
    llm = factory.build_llm(cfg)

    assert isinstance(llm, RetryingVisionLLM)
    assert llm.inner.kind == "lmstudio"
    assert spy_adapters["lmstudio"] == {
        "base_url": "http://localhost:1234/v1",
        "model": "gemma-3-12b",
        "temperature": 0.1,
    }


def test_build_gemini_wraps_in_retry(spy_adapters) -> None:
    cfg = LLMConfig(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="secret",
        temperature=0.3,
    )
    llm = factory.build_llm(cfg)

    assert isinstance(llm, RetryingVisionLLM)
    assert llm.inner.kind == "gemini"
    assert spy_adapters["gemini"] == {
        "model": "gemini-2.5-flash",
        "api_key": "secret",
        "temperature": 0.3,
    }


def test_unknown_provider_is_rejected(spy_adapters) -> None:
    cfg = LLMConfig(provider="lmstudio", model="m")
    cfg.provider = "ollama"  # sin validate_assignment: simula config corrupta
    with pytest.raises(ValueError, match="no soportado"):
        factory.build_llm(cfg)
