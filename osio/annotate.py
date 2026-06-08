"""Rejilla etiquetada superpuesta con Pillow (Fase 3, §3, nodo `annotate`).

Dibuja una rejilla NxM sobre el frame capturado y rotula cada celda con las
**coordenadas normalizadas `[0,1]`** de su centro. Es la ayuda visual de *grounding*
del §3: no es visión por computador (solo dibujo), y le da al modelo una referencia
directa para estimar las fracciones que luego devuelve en `Action.x/y`. El mapeo de
esas fracciones a píxeles de pantalla es cosa exclusiva de `ActionExecutor`.

> El *Set-of-Marks* opcional (§3) queda fuera del v1; este módulo deja el punto de
> extensión (parámetros de dibujo) sin implementarlo.
"""

from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

from agent.state import Grid

#: Colores por defecto de líneas y etiquetas. Rojo puro para que destaque sobre
#: capturas de juego y sea trivial de localizar (lo aprovechan los tests).
_LINE_COLOR = (255, 0, 0)
_LABEL_COLOR = (255, 0, 0)
#: Desplazamiento de la etiqueta respecto al borde superior-izquierdo de su celda,
#: para que el texto no caiga sobre la fila/columna 0 (límites del recorte).
_LABEL_OFFSET = 2


def annotate_grid(
    image_png: bytes,
    grid: Grid,
    *,
    line_color: tuple[int, int, int] = _LINE_COLOR,
    label_color: tuple[int, int, int] = _LABEL_COLOR,
) -> bytes:
    """Superpone una rejilla `grid.cols`×`grid.rows` etiquetada y devuelve PNG.

    Dibuja `cols - 1` líneas verticales interiores y `rows - 1` horizontales (sin
    repintar el borde del recorte) y rotula el centro de cada celda con sus coords
    normalizadas. Conserva las dimensiones del frame de entrada.
    """

    img = Image.open(io.BytesIO(image_png)).convert("RGB")
    draw = ImageDraw.Draw(img)
    width, height = img.size
    font = ImageFont.load_default()

    # Líneas verticales interiores (separan columnas).
    for col in range(1, grid.cols):
        x = round(col * width / grid.cols)
        draw.line([(x, 0), (x, height)], fill=line_color, width=1)

    # Líneas horizontales interiores (separan filas).
    for row in range(1, grid.rows):
        y = round(row * height / grid.rows)
        draw.line([(0, y), (width, y)], fill=line_color, width=1)

    # Etiqueta cada celda con las coords normalizadas de su centro: referencia
    # directa para que el modelo estime las fracciones de `Action.x/y`.
    for col in range(grid.cols):
        for row in range(grid.rows):
            cx = (col + 0.5) / grid.cols
            cy = (row + 0.5) / grid.rows
            px = round(col * width / grid.cols) + _LABEL_OFFSET
            py = round(row * height / grid.rows) + _LABEL_OFFSET
            draw.text((px, py), f"{cx:.2f},{cy:.2f}", fill=label_color, font=font)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()
