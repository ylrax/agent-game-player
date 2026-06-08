# Plan de implementación — Agente autónomo de juegos

> Borrador para revisión. Deriva de [arquitectura-agente-juegos.md](arquitectura-agente-juegos.md)
> y respeta las reglas duras de [../CLAUDE.md](../CLAUDE.md).
> Estrategia: **contratos primero, integración end-to-end al final**. Una fase = un
> incremento con tests verdes + un commit pequeño. No implementar varias fases de golpe.

## Principios que guían el orden

- **Los contratos antes que las implementaciones.** `AgentDecision`, `Action`, los
  `*Config` y el `Protocol VisionLLM` son el eje del sistema: todo lo demás (grafo,
  ejecutor, traza, API) depende de ellos. Se congelan primero para que las capas de
  arriba se construyan contra interfaces estables y testeables con dobles.
- **Cada capa testeable en aislamiento** con *fakes*, sin pantalla real ni LLM real,
  hasta la última fase.
- **El LLM solo se toca a través de `VisionLLM`** (regla dura). Los SDKs viven en sus
  adaptadores y nada más.
- **Coordenadas normalizadas `[0,1]`**; el mapeo a píxeles vive solo en `ActionExecutor`.

---

## Fase 0 — Bootstrap del proyecto (andamiaje)

**Objetivo:** dejar el repo listo para construir, con dependencias y árbol de módulos.

- Añadir dependencias del stack con `uv add`:
  `langgraph`, `langgraph-checkpoint`, `fastapi`, `uvicorn[standard]`, `streamlit`,
  `pydantic>=2`, `openai`, `google-genai`, `mss`, `pillow`, `pyautogui`, `pyyaml`,
  `httpx` (cliente de la UI). Dev: `pytest`, `pytest-asyncio`, `respx`/`httpx` mocks.
- Crear el árbol de paquetes vacío de §10 del spec (`api/`, `agent/`, `llm/`, `osio/`,
  `tracing/`, `ui/`, `configs/`, `tests/`) con `__init__.py` donde aplique.
  > Renombrados respecto a §10: `io/`→`osio/`, `trace/`→`tracing/`, `test/`→`tests/`
  > para no sombrear los módulos homónimos de la stdlib (`io`, `trace`) ni el paquete
  > interno `test` de CPython. Ver nota en §10 del spec.
- Decidir manejo de `.env` (`python-dotenv`, ya en deps) para `GEMINI_API_KEY`.

**Criterio de cierre:** `uv sync` ok, `uv run pytest -q` corre (0 tests aún), imports
de paquetes vacíos resuelven.

---

## Fase 1 — Contratos núcleo (esquemas + interfaz) ⬅️ pieza central

**Objetivo:** congelar todos los contratos Pydantic y la interfaz `VisionLLM`. Sin lógica.

- [llm/base.py](../llm/base.py):
  - `ActionType` (Enum), `Action`, `AgentDecision` (tal cual §5 del spec).
  - `Protocol VisionLLM` con `decide(*, image_png, system_prompt, context) -> AgentDecision`.
- [agent/state.py](../agent/state.py):
  - `GameConfig`, `LLMConfig`, `CaptureConfig` (region, grid, interval_s),
    `RunConfig` (mode, max_steps, stuck_threshold) — espejo de la plantilla YAML (§9).
  - `AgentState` (`TypedDict` con reductores `Annotated[list, operator.add]` en
    `history`/`trace`), §4 del spec.
- [tracing/store.py](../tracing/store.py) — solo el modelo `TraceEntry` (§8) en esta fase;
  el almacén llega en la Fase 4.
- Carga de configuración: `load_game_config(path) -> GameConfig` (YAML → Pydantic),
  con validación estricta.

**Tests (unitarios, sin I/O):**
- `AgentDecision` valida/rechaza JSON (coords fuera de `[0,1]`, `confidence` fuera de
  rango, `action.type` inválido).
- Round-trip `model_json_schema()` (lo consumen los adaptadores).
- `load_game_config` sobre un YAML de ejemplo produce los `*Config` esperados.

**Criterio de cierre:** esquemas estables y testeados. **No se vuelven a cambiar a la
ligera**; cualquier cambio posterior se trata como cambio de contrato.

---

## Fase 2 — Adaptadores LLM + fábrica

**Objetivo:** dos implementaciones intercambiables de `VisionLLM`, validadas contra el
mismo `AgentDecision`.

- [llm/lmstudio.py](../llm/lmstudio.py) — `LMStudioVisionLLM` (OpenAI-compatible,
  `response_format=json_schema`).
- [llm/gemini.py](../llm/gemini.py) — `GeminiVisionLLM` (`response_schema`).
- [llm/factory.py](../llm/factory.py) — `build_llm(cfg: LLMConfig)` con `match`/`case`.
- **Capa de retry/re-prompt** si `model_validate_json` falla (mitigación para modelos
  débiles, §5 nota). Decidir dónde vive: en cada adaptador o un wrapper común
  → **propongo wrapper común** `RetryingVisionLLM` para no duplicar.

**Tests:** clientes HTTP/SDK *mockeados* (no red real). Verificar construcción del
mensaje multimodal (b64 en LM Studio, `Part.from_bytes` en Gemini), parseo correcto y
que el retry reintenta ante JSON inválido y se rinde tras N intentos.

**Pregunta abierta:** ¿el retry re-prompta con el error de validación incluido? (mejora
el éxito en Gemma). Confirmar antes de implementar.

---

## Fase 3 — Capa de I/O (captura · anotación · ejecutor)

**Objetivo:** percepción y actuación sobre el SO, con el contrato de coordenadas.

- [osio/capture.py](../osio/capture.py) — captura de región fija con `mss` → PNG bytes.
- [osio/annotate.py](../osio/annotate.py) — rejilla etiquetada NxM con Pillow (dibujo, no VC).
- [osio/executor.py](../osio/executor.py) — `ActionExecutor`: **único** sitio con el mapeo
  `normalizado → píxel` (`screen = left + x·width`). Cubre los 8 `ActionType`.
  `pyautogui.FAILSAFE = True`.

**Tests (sin pantalla/ratón reales):**
- Mapeo `_xy` determinista: casos `(0,0)`, `(1,1)`, `(0.5,0.5)` con regiones conocidas.
- `annotate` sobre un PNG sintético produce imagen con la rejilla esperada (dimensiones,
  nº de líneas) — sin capturar pantalla.
- `ActionExecutor.run` con `pyautogui` *mockeado*: cada `ActionType` invoca la llamada
  correcta con las coords mapeadas; `wait`/`done` no actúan.

> Nota: el *Set-of-Marks* opcional (§3) queda **fuera del v1**; dejar solo el punto de
> extensión por configuración, sin implementarlo.

---

## Fase 4 — Trazabilidad

**Objetivo:** persistir una `TraceEntry` por ciclo + miniatura.

- [tracing/store.py](../tracing/store.py) — escritura JSONL `trace_{session_id}.jsonl` +
  guardado de miniatura del frame anotado en disco. Lectura paginada (la consume la API).

**Tests:** round-trip escritura/lectura JSONL; la miniatura se crea con tamaño reducido;
paginación devuelve rangos correctos.

---

## Fase 5 — Nodos cognitivos + grafo LangGraph

**Objetivo:** ensamblar el ciclo percibir→razonar→decidir→actuar→verificar como máquina
de estados, contra las interfaces de las fases 1–4.

- [agent/prompts.py](../agent/prompts.py) — `system_prompt` desde `GameConfig.game`;
  `context` desde el `history` resumido (memoria de sesión).
- [agent/nodes.py](../agent/nodes.py) — `capture`, `annotate`, `reason` (usa `VisionLLM`),
  `execute` (usa `ActionExecutor`), `verify` (hash perceptual / diff + `stuck_count`),
  `recover` (segunda llamada LLM).
- [agent/graph.py](../agent/graph.py) — `build_graph(llm, executor, cfg)` con aristas
  condicionales (`done`/`max_steps` → END; `stuck > N` → recover), `MemorySaver` con
  `thread_id = session_id`, e `interrupt_before=["execute"]` en modo `step`.

**Tests (con *fakes*):** `VisionLLM` falso (devuelve decisiones programadas) y
`ActionExecutor` falso. Verificar:
- Camino feliz: el grafo recorre los nodos y termina en `done`.
- `max_steps` corta el bucle.
- `verify` incrementa `stuck_count` y dispara `recover` al superar el umbral.
- Modo `step`: el grafo se interrumpe antes de `execute`; reanudar con `invoke(None)`
  ejecuta; rechazar salta la acción y re-observa.
- `history`/`trace` acumulan vía reductores dentro del thread.

---

## Fase 6 — API FastAPI (host del agente)

**Objetivo:** alojar el bucle como tarea de fondo y exponer el control REST. El bucle
**nunca** vive en Streamlit (regla dura).

- [api/session.py](../api/session.py) — ciclo de vida de sesión: compila grafo, lanza
  bucle de fondo, gestiona pausa/reanudar/abortar y la acción pendiente del modo step.
- [api/main.py](../api/main.py) — endpoints §6:
  `/session/start|pause|resume|step|approve|stop`, `/session/state`, `/session/trace`.

**Tests:** `fastapi.testclient.TestClient` con grafo/sesión *stubbeados*. Verificar:
arranque crea sesión y thread; `state` refleja última decisión; `approve` reanuda;
`stop` descarta el thread (independencia entre sesiones). Sin pantalla ni LLM reales.

**Pregunta abierta:** ¿bucle de fondo con `asyncio.Task` o `threading`? `pyautogui` es
síncrono y bloqueante → **propongo hilo dedicado por sesión** con cola de comandos.
Confirmar antes de implementar.

---

## Fase 7 — UI Streamlit (cliente fino)

**Objetivo:** panel de control y monitorización que **solo llama a la API** y pinta.

- [ui/streamlit_app.py](../ui/streamlit_app.py) — editor de configuración (envía a
  `/session/start`), botones pausar/reanudar/aprobar/abortar, visor de estado, última
  decisión (observación/razonamiento/acción) y traza con miniaturas (lee
  `/session/state` y `/session/trace`). Cero lógica de agente.

**Verificación:** manual/humo (Streamlit no se presta a tests unitarios). Confirmar que
no importa nada de `agent/`, `osio/` ni `llm/` — solo el cliente HTTP.

---

## Fase 8 — Integración end-to-end con juego de prueba (2048)

**Objetivo:** el sistema completo juega un juego real de principio a fin.

- [configs/2048.yaml](../configs/2048.yaml) — plantilla de §9 (region de captura real,
  rejilla, objetivo/reglas, `provider`, `mode`, `max_steps`, `stuck_threshold`).
- Arranque real: `uv run uvicorn api.main:app --reload` + `uv run streamlit run ui/streamlit_app.py`.
- Sesión sobre 2048 en navegador con un proveedor real (LM Studio local o Gemini).

**Criterio de cierre (verificación manual guiada):**
- Modo `step`: el agente propone acciones coherentes y se ejecutan tras aprobación.
- Modo `auto`: completa varios ciclos; `verify`/`recover` reaccionan ante atascos.
- La traza JSONL + miniaturas se genera y la UI la muestra.
- Cambiar `provider` (lmstudio ↔ gemini) es **solo** un cambio en el YAML.

---

## Resumen de dependencias entre fases

```
F0 bootstrap
  └─ F1 contratos ──┬─ F2 LLM (factory + retry)
                    ├─ F3 I/O (capture/annotate/executor)
                    └─ F4 traza
                         └─ F5 nodos + grafo  (necesita F1–F4)
                              └─ F6 API        (necesita F5)
                                   └─ F7 UI    (necesita F6)
                                        └─ F8 end-to-end (todo)
```

F2, F3 y F4 son **paralelizables** una vez cerrada F1 (todas dependen solo de contratos).

## Decisiones pendientes de confirmar antes de codificar

1. **Retry del LLM:** ¿wrapper común `RetryingVisionLLM` (mi propuesta) o lógica por
   adaptador? ¿Se re-prompta incluyendo el error de validación?
2. **Concurrencia del bucle (F6):** ¿hilo dedicado por sesión (mi propuesta, por
   `pyautogui` bloqueante) o `asyncio.Task`?
3. **Heurística de `verify` (F5):** ¿hash perceptual (p. ej. `imagehash`, dependencia
   extra) o diferencia simple de bytes/MSE sin dependencia? Afecta a deps de F0.
4. **Almacén de traza (F4):** ¿JSONL es suficiente para v1 o queremos ya SQLite?
   El spec dice JSONL primero; lo asumo salvo que prefieras lo otro.
