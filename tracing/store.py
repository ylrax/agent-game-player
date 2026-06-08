"""Trazabilidad de nivel medio: el modelo `TraceEntry` y su almacén (§8).

El contrato `TraceEntry` se congeló en la Fase 1. La Fase 4 añade el almacén
`TraceStore`: una `TraceEntry` por ciclo en un JSONL por sesión
(`trace_{session_id}.jsonl`) más la miniatura del frame anotado en disco, con
lectura paginada para que la API la sirva (§6, `/session/trace`). Sin *logging*
exhaustivo: una línea + una miniatura por ciclo.

La tripleta percibió/razonó/ejecutó sale casi gratis de `AgentDecision` (§5), así
que el almacén solo persiste; no interpreta. El único acoplamiento con I/O aquí es
Pillow para reducir la miniatura (no es visión por computador, solo *resize*).
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from llm.base import Action

#: Tamaño máximo (ancho, alto) de la miniatura del frame anotado. Pillow conserva
#: la relación de aspecto al hacer `thumbnail`, así que es una cota superior.
_THUMBNAIL_SIZE = (256, 256)


class TraceEntry(BaseModel):
    """Una entrada de traza por ciclo: la tripleta percibió/razonó/ejecutó (§8).

    Suficiente para auditar un ciclo sin *logging* exhaustivo. `thumbnail_path`
    apunta a la miniatura del frame anotado (guardada por el almacén en Fase 4).
    """

    step: int
    ts: float
    thumbnail_path: str  # miniatura del frame anotado
    observation: str  # QUE percibio
    reasoning: str  # QUE razono
    action: Action  # QUE ejecuto
    exec_status: str  # ok | error | skipped
    confidence: float = Field(..., ge=0, le=1)
    provider: str  # lmstudio | gemini
    latency_ms: int


class TraceStore:
    """Almacén de traza por sesión: JSONL append-only + miniaturas (§8).

    Una instancia gestiona la traza de *una* sesión. Distribuye los artefactos así
    (con `root="traces"` y `session_id="sess"`):

    - `traces/trace_sess.jsonl` — una `TraceEntry` por línea (orden de ciclo).
    - `traces/sess/0003.png`    — miniatura reducida del frame anotado del paso 3.

    Responsabilidades separadas y testeables en aislamiento: `save_thumbnail`
    reduce y guarda el frame devolviendo la ruta que va en `TraceEntry.thumbnail_path`;
    `append` persiste la entrada; `read`/`count` la sirven paginada a la API. El
    almacén no construye la `TraceEntry` (eso es del nodo de la Fase 5): solo escribe
    y lee, para no acoplar la traza al ciclo cognitivo.

    Al terminar la sesión el *thread* de LangGraph se descarta (independencia entre
    sesiones, §7); estos ficheros quedan como auditoría persistente en disco.
    """

    def __init__(
        self,
        session_id: str,
        *,
        root: str | Path = "traces",
        thumbnail_size: tuple[int, int] = _THUMBNAIL_SIZE,
    ) -> None:
        self.session_id = session_id
        self.root = Path(root)
        self.thumbnail_size = thumbnail_size

    @property
    def jsonl_path(self) -> Path:
        """Ruta del JSONL de esta sesión (`{root}/trace_{session_id}.jsonl`)."""

        return self.root / f"trace_{self.session_id}.jsonl"

    @property
    def thumbnails_dir(self) -> Path:
        """Directorio de miniaturas de esta sesión (`{root}/{session_id}`)."""

        return self.root / self.session_id

    def save_thumbnail(self, frame_annotated: bytes, step: int) -> str:
        """Reduce el frame anotado, lo guarda como PNG y devuelve su ruta.

        La ruta devuelta (relativa a `root`, en formato POSIX) es la que el nodo
        pone en `TraceEntry.thumbnail_path`. `Image.thumbnail` conserva la relación
        de aspecto: `thumbnail_size` es una cota superior, no un tamaño exacto.
        """

        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)
        path = self.thumbnails_dir / f"{step:04d}.png"

        img = Image.open(io.BytesIO(frame_annotated))
        img.thumbnail(self.thumbnail_size)
        img.save(path, format="PNG")

        return path.as_posix()

    def append(self, entry: TraceEntry) -> None:
        """Anexa `entry` como una línea JSON al JSONL de la sesión (append-only)."""

        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")

    def read(self, *, offset: int = 0, limit: int | None = None) -> list[TraceEntry]:
        """Lee entradas paginadas en orden de ciclo (`offset`/`limit`).

        Devuelve `[]` si aún no hay JSONL. Con `limit=None` lee hasta el final
        desde `offset`. Las líneas en blanco se ignoran (robustez ante un escritor
        interrumpido a media línea).
        """

        if not self.jsonl_path.exists():
            return []

        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            lines = [line for line in fh if line.strip()]

        end = None if limit is None else offset + limit
        return [TraceEntry.model_validate_json(line) for line in lines[offset:end]]

    def count(self) -> int:
        """Número de entradas persistidas (para paginación de la API)."""

        if not self.jsonl_path.exists():
            return 0
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
