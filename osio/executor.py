"""`ActionExecutor`: traduce una `Action` a clics/teclas reales (Fase 3, §5, nodo `execute`).

Este es el **único** punto del sistema donde las coordenadas normalizadas `[0,1]`
que devuelve el modelo se convierten en píxeles de pantalla (regla dura de CLAUDE.md):
`screen = left + x·width`. Cubre los ocho `ActionType` del contrato (§5); `wait` y
`done` no actúan sobre el SO. `pyautogui.FAILSAFE = True` deja la esquina superior
izquierda como parada de emergencia. Es el único módulo que conoce `pyautogui`.
"""

from __future__ import annotations

import pyautogui

from agent.state import Region
from llm.base import Action, ActionType

pyautogui.FAILSAFE = True

#: Duración del arrastre en segundos: un drag instantáneo suele perderse en juegos
#: web con manejadores de arrastre; 0.4 s es un compromiso fiable (espejo del spec §5).
_DRAG_DURATION_S = 0.4


class ActionExecutor:
    """Ejecuta `Action`s sobre el SO mapeando coords normalizadas a la región fija."""

    def __init__(self, region: Region) -> None:
        self.region = region

    def _xy(self, x: float, y: float) -> tuple[int, int]:
        """Mapea una coordenada normalizada `[0,1]` a píxel absoluto de pantalla."""

        return (
            self.region.left + int(x * self.region.width),
            self.region.top + int(y * self.region.height),
        )

    def run(self, action: Action) -> None:
        """Ejecuta `action`. `wait`/`done` son no-ops (re-observar / fin de sesión)."""

        match action.type:
            case ActionType.CLICK:
                pyautogui.click(*self._xy(action.x, action.y))
            case ActionType.DOUBLE_CLICK:
                pyautogui.doubleClick(*self._xy(action.x, action.y))
            case ActionType.RIGHT_CLICK:
                pyautogui.click(*self._xy(action.x, action.y), button="right")
            case ActionType.DRAG:
                pyautogui.moveTo(*self._xy(action.x, action.y))
                pyautogui.dragTo(
                    *self._xy(action.x2, action.y2), duration=_DRAG_DURATION_S
                )
            case ActionType.KEY:
                pyautogui.press(action.keys[0])
            case ActionType.HOTKEY:
                pyautogui.hotkey(*action.keys)
            case ActionType.WAIT | ActionType.DONE:
                pass
