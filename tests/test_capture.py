"""Tests de la captura de región (Fase 3): sin pantalla real.

`mss.mss` se *mockea* para devolver un frame sintético diminuto, de modo que el test
no toca la pantalla. Verifica que el `monitor` pasado a `grab` refleja la `Region` y
que la salida son bytes PNG válidos.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.state import Region
from osio import capture as capture_mod
from osio.capture import capture_region

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def patched_mss(monkeypatch):
    """Parchea `mss.mss` con un doble que registra el `monitor` y devuelve un frame 2x2."""

    captured: dict = {}

    class FakeSct:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def grab(self, monitor):
            captured["monitor"] = monitor
            # Frame RGB 2x2 sintético (12 bytes), suficiente para `to_png`.
            return SimpleNamespace(rgb=b"\x00\x10\x20" * 4, size=(2, 2))

    monkeypatch.setattr(capture_mod.mss, "mss", lambda: FakeSct())
    return captured


def test_capture_region_builds_monitor_and_returns_png(patched_mss) -> None:
    region = Region(left=700, top=300, width=500, height=400)

    out = capture_region(region)

    assert patched_mss["monitor"] == {
        "left": 700,
        "top": 300,
        "width": 500,
        "height": 400,
    }
    assert out.startswith(PNG_MAGIC)
