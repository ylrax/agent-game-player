"""Captura de la región fija de pantalla con `mss` (Fase 3, §3, nodo `capture`).

Toma el recorte `(left, top, width, height)` declarado en la plantilla del juego
(`CaptureConfig.region`, §9) y devuelve sus bytes PNG. Es percepción pura: ni dibuja
la rejilla (eso es `annotate`) ni interpreta nada (eso es `reason`). El paquete se
llama `osio` —no `io`— precisamente para no sombrear la stdlib `io` que usamos aquí
y que importan Pillow/mss internamente (nota de Fase 0 en el spec, §10).
"""

from __future__ import annotations

import mss
import mss.tools

from agent.state import Region


def capture_region(region: Region) -> bytes:
    """Captura `region` de la pantalla y la devuelve como bytes PNG.

    El mapeo de la región a coordenadas de pantalla es directo (la región ya viene
    en píxeles absolutos); el único mapeo *normalizado → píxel* del sistema vive en
    `ActionExecutor`, no aquí (regla dura de CLAUDE.md).
    """

    monitor = {
        "left": region.left,
        "top": region.top,
        "width": region.width,
        "height": region.height,
    }
    with mss.mss() as sct:
        shot = sct.grab(monitor)
    return mss.tools.to_png(shot.rgb, shot.size)
