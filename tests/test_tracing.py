"""Tests de trazabilidad (§8): contrato `TraceEntry` (Fase 1) + almacén (Fase 4).

El almacén se prueba contra un `tmp_path`: no hay pantalla ni LLM reales. Cubre el
round-trip de escritura/lectura JSONL, que la miniatura se crea reducida y que la
paginación devuelve los rangos correctos.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image
from pydantic import ValidationError

from llm.base import Action, ActionType
from tracing.store import TraceEntry, TraceStore


def _entry(step: int, *, thumbnail_path: str = "x.png") -> TraceEntry:
    """Fabrica una `TraceEntry` mínima y válida para los tests del almacén."""

    return TraceEntry(
        step=step,
        ts=1717000000.0 + step,
        thumbnail_path=thumbnail_path,
        observation=f"obs {step}",
        reasoning=f"raz {step}",
        action=Action(type=ActionType.KEY, keys=["left"]),
        exec_status="ok",
        confidence=0.5,
        provider="lmstudio",
        latency_ms=100 + step,
    )


def _png_bytes(size: tuple[int, int]) -> bytes:
    """Genera un PNG sintético del tamaño dado (frame anotado de mentira)."""

    buffer = io.BytesIO()
    Image.new("RGB", size, color=(10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_trace_entry_round_trips() -> None:
    entry = TraceEntry(
        step=3,
        ts=1717000000.0,
        thumbnail_path="traces/sess/0003.png",
        observation="Cuatro fichas en el tablero.",
        reasoning="Conviene mover a la izquierda.",
        action=Action(type=ActionType.KEY, keys=["left"]),
        exec_status="ok",
        confidence=0.7,
        provider="lmstudio",
        latency_ms=820,
    )
    restored = TraceEntry.model_validate_json(entry.model_dump_json())
    assert restored == entry
    assert restored.action.type is ActionType.KEY


def test_trace_entry_confidence_is_bounded() -> None:
    with pytest.raises(ValidationError):
        TraceEntry(
            step=0,
            ts=0.0,
            thumbnail_path="x.png",
            observation="o",
            reasoning="r",
            action=Action(type=ActionType.WAIT),
            exec_status="ok",
            confidence=1.5,
            provider="gemini",
            latency_ms=10,
        )


def test_store_round_trips_jsonl(tmp_path) -> None:
    store = TraceStore("sess", root=tmp_path)
    written = [_entry(i) for i in range(3)]
    for entry in written:
        store.append(entry)

    assert store.jsonl_path == tmp_path / "trace_sess.jsonl"
    assert store.count() == 3
    assert store.read() == written


def test_store_read_is_empty_before_any_write(tmp_path) -> None:
    store = TraceStore("sess", root=tmp_path)
    assert store.read() == []
    assert store.count() == 0


def test_store_pagination_returns_correct_ranges(tmp_path) -> None:
    store = TraceStore("sess", root=tmp_path)
    for i in range(5):
        store.append(_entry(i))

    page = store.read(offset=1, limit=2)
    assert [e.step for e in page] == [1, 2]

    # `limit=None` lee hasta el final desde el offset.
    assert [e.step for e in store.read(offset=3)] == [3, 4]
    # Offset más allá del final no rompe: devuelve vacío.
    assert store.read(offset=10) == []


def test_store_saves_reduced_thumbnail(tmp_path) -> None:
    store = TraceStore("sess", root=tmp_path, thumbnail_size=(32, 32))
    frame = _png_bytes((640, 480))

    rel_path = store.save_thumbnail(frame, step=7)

    saved = tmp_path / "sess" / "0007.png"
    assert saved.exists()
    assert rel_path == saved.as_posix()
    with Image.open(saved) as thumb:
        # Reducida y con aspecto conservado: cabe en 32x32 pero no es 640x480.
        assert thumb.width <= 32 and thumb.height <= 32
        assert thumb.size != (640, 480)
