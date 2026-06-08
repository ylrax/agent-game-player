"""Tests de la rejilla anotada (Fase 3): sin capturar pantalla.

Parte de un PNG sintético en memoria (Pillow), lo anota y comprueba que conserva las
dimensiones y dibuja el número esperado de líneas interiores: `cols - 1` verticales y
`rows - 1` horizontales. Las cuenta sobre la fila/columna 0, donde —por construcción—
solo caen líneas de rejilla y nunca etiquetas (van desplazadas hacia el interior).
"""

from __future__ import annotations

import io

from PIL import Image

from agent.state import Grid
from osio.annotate import annotate_grid

_LINE = (255, 0, 0)


def _white_png(width: int, height: int) -> bytes:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def test_annotate_preserves_size_and_draws_grid_lines() -> None:
    width, height = 400, 300
    grid = Grid(cols=4, rows=3)

    out = annotate_grid(_white_png(width, height), grid)
    img = Image.open(io.BytesIO(out)).convert("RGB")

    # Dimensiones intactas.
    assert img.size == (width, height)

    # Líneas verticales interiores: pixeles de línea en la fila 0 (sin etiquetas).
    top_row = [img.getpixel((x, 0)) for x in range(width)]
    assert top_row.count(_LINE) == grid.cols - 1

    # Líneas horizontales interiores: pixeles de línea en la columna 0.
    left_col = [img.getpixel((0, y)) for y in range(height)]
    assert left_col.count(_LINE) == grid.rows - 1


def test_annotate_labels_cell_centers() -> None:
    # Con etiquetas activas hay tinta rojiza más allá de las dos líneas interiores:
    # los glifos de las etiquetas de centro de celda (el font por defecto suaviza
    # bordes, así que se cuentan píxeles "rojizos", no rojo puro exacto).
    grid = Grid(cols=2, rows=2)
    out = annotate_grid(_white_png(200, 200), grid)
    img = Image.open(io.BytesIO(out)).convert("RGB")

    def _is_reddish(px: tuple[int, int, int]) -> bool:
        r, g, b = px
        return r > g and r > b and g < 200

    reddish = sum(
        _is_reddish(img.getpixel((x, y)))
        for x in range(img.width)
        for y in range(img.height)
    )
    # Las dos líneas interiores aportan 200 + 200 - 1 = 399 px; cualquier exceso
    # son los glifos de las cuatro etiquetas.
    assert reddish > 399
