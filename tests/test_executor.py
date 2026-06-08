"""Tests del `ActionExecutor` (Fase 3): sin ratón/teclado reales.

`pyautogui` se *mockea* con un grabador de llamadas. Se verifica el mapeo determinista
`normalizado → píxel` (`_xy`) y que cada `ActionType` invoca la llamada correcta con
las coordenadas ya mapeadas; `wait`/`done` no actúan.
"""

from __future__ import annotations

import pytest

from agent.state import Region
from llm.base import Action, ActionType
from osio import executor as executor_mod
from osio.executor import ActionExecutor

# Región conocida: facilita comprobar el mapeo a mano.
REGION = Region(left=700, top=300, width=500, height=500)


class FakePyAutoGUI:
    """Doble de `pyautogui` que registra cada llamada como `(nombre, args, kwargs)`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def _record(self, name):
        def fn(*args, **kwargs):
            self.calls.append((name, args, kwargs))

        return fn

    def __getattr__(self, name):  # click, doubleClick, moveTo, dragTo, press, hotkey…
        return self._record(name)


@pytest.fixture
def fake_gui(monkeypatch):
    gui = FakePyAutoGUI()
    monkeypatch.setattr(executor_mod, "pyautogui", gui)
    return gui


def test_xy_mapping_is_deterministic() -> None:
    ex = ActionExecutor(REGION)
    assert ex._xy(0.0, 0.0) == (700, 300)
    assert ex._xy(1.0, 1.0) == (1200, 800)
    assert ex._xy(0.5, 0.5) == (950, 550)


def test_click_maps_coords(fake_gui) -> None:
    ActionExecutor(REGION).run(Action(type=ActionType.CLICK, x=0.5, y=0.5))
    assert fake_gui.calls == [("click", (950, 550), {})]


def test_double_click_maps_coords(fake_gui) -> None:
    ActionExecutor(REGION).run(Action(type=ActionType.DOUBLE_CLICK, x=0.0, y=0.0))
    assert fake_gui.calls == [("doubleClick", (700, 300), {})]


def test_right_click_uses_button_right(fake_gui) -> None:
    ActionExecutor(REGION).run(Action(type=ActionType.RIGHT_CLICK, x=1.0, y=1.0))
    assert fake_gui.calls == [("click", (1200, 800), {"button": "right"})]


def test_drag_moves_then_drags(fake_gui) -> None:
    ActionExecutor(REGION).run(
        Action(type=ActionType.DRAG, x=0.0, y=0.0, x2=1.0, y2=1.0)
    )
    move, drag = fake_gui.calls
    assert move == ("moveTo", (700, 300), {})
    name, args, kwargs = drag
    assert name == "dragTo"
    assert args == (1200, 800)
    assert kwargs["duration"] == executor_mod._DRAG_DURATION_S


def test_key_presses_first_key(fake_gui) -> None:
    ActionExecutor(REGION).run(Action(type=ActionType.KEY, keys=["enter"]))
    assert fake_gui.calls == [("press", ("enter",), {})]


def test_hotkey_spreads_keys(fake_gui) -> None:
    ActionExecutor(REGION).run(Action(type=ActionType.HOTKEY, keys=["ctrl", "z"]))
    assert fake_gui.calls == [("hotkey", ("ctrl", "z"), {})]


@pytest.mark.parametrize("action_type", [ActionType.WAIT, ActionType.DONE])
def test_wait_and_done_are_noops(fake_gui, action_type) -> None:
    ActionExecutor(REGION).run(Action(type=action_type))
    assert fake_gui.calls == []
