# Agente autónomo para juegos casuales / por turnos en navegador

Documento de diseño de arquitectura · sistema agéntico local · Python + LangGraph + Streamlit

---

## 0. Resumen de decisiones

| Decisión | Veredicto | Justificación corta |
|---|---|---|
| Arquitectura | **Agente único con grafo cognitivo modular** (no multi-agente) | Flujo secuencial por turnos, sin concurrencia ni negociación; los "roles" son nodos del grafo, no agentes autónomos |
| Memoria entre sesiones | **No** | Las sesiones son independientes por requisito y el juego cambia; no aporta y rompe la independencia |
| Memoria dentro de la sesión | **Sí (esencial)** | Detectar bucles, no repetir acciones fallidas, mantener creencia de estado |
| FastAPI | **Sí (incluir)** | Desacopla el bucle del agente (largo y con estado) del modelo de *rerun* de Streamlit; da superficie de control limpia |
| Grounding de acciones | **Rejilla anotada + coordenadas normalizadas** | Hace fiable un modelo 12B sin VC clásica; el recorte fijo da un mapeo determinista píxel→pantalla |
| Llamadas al LLM por ciclo | **Una principal** (percibir+razonar+decidir juntos) | El modelo necesita la imagen para ambas cosas; menos latencia en local; produce de un golpe la tripleta de trazabilidad |

---

## 1. Arquitectura: agente único vs. multi-agente

### Veredicto: agente único con un grafo cognitivo modular

Un sistema **multi-agente** (varios agentes autónomos con objetivos propios que negocian o se reparten trabajo) **no aporta nada aquí** y añade coste:

- El entorno es **secuencial y por turnos**: se observa, se decide, se actúa, se repite. No hay tareas paralelas que repartir.
- No hay concurrencia ni múltiples instancias (requisito explícito).
- No hay subproblemas independientes que justifiquen agentes especializados compitiendo o coordinándose.

Lo que sí conviene es **descomponer la cognición de un único agente en nodos especializados** dentro de un grafo de LangGraph. Esto da "roles claros" sin el sobrecoste de coordinación de un verdadero multi-agente.

### Roles (= nodos del grafo)

| Rol / nodo | Responsabilidad | ¿Usa LLM? |
|---|---|---|
| **Capturador** (`capture`) | Captura el fragmento fijo de pantalla | No |
| **Anotador** (`annotate`) | Superpone rejilla etiquetada (y opcionalmente marcas) sobre la imagen | No (dibujo, no VC) |
| **Razonador** (`reason`) | Núcleo: imagen → `{observación, razonamiento, acción}` estructurado | **Sí** (visión multimodal) |
| **Ejecutor** (`execute`) | Traduce la acción a clics/teclas reales sobre el SO | No |
| **Verificador** (`verify`) | Heurística de progreso: ¿cambió la pantalla? ¿estamos atascados? | No (puede escalar) |
| **Recuperador** (`recover`) | Reflexión cuando se detecta atasco (rol que solo aparece bajo demanda) | **Sí** (segunda llamada) |
| **Compuerta humana** (gate) | Punto de aprobación en modo paso a paso | — |

> El `recover` es lo más parecido a un "segundo agente" que justifico: una **reflexión de recuperación** que solo se invoca cuando el verificador detecta un bucle. No es un agente concurrente; es un nodo condicional con otro *prompt*.

---

## 2. Componentes del sistema (vista física)

```mermaid
flowchart LR
    subgraph Win[Host Windows]
        UI[Streamlit\npanel de control]
        subgraph API[FastAPI · host del agente]
            LG[LangGraph runtime\n+ estado de sesion]
            TRACE[(Trace store\nJSONL / SQLite)]
        end
        CAP[Captura\nregion fija]
        EXE[ActionExecutor\npyautogui]
        BROWSER[Navegador\ncon el juego]
        LLM{{VisionLLM\nintercambiable}}
    end

    UI <-->|REST: start/pause/step/approve/state/trace| API
    API --> LG
    LG --> CAP
    LG --> LLM
    LG --> EXE
    CAP -.captura.-> BROWSER
    EXE -.clics/teclas.-> BROWSER
    LG --> TRACE
    UI -->|lee traza/estado| TRACE
```

Todo corre en la **misma máquina Windows** porque el ejecutor necesita acceso al escritorio (ratón/teclado reales) y la captura es de esa misma pantalla. Gemini sale a la nube; LM Studio es local.

---

## 3. Flujo del sistema: percepción → razonamiento → acción → trazabilidad

Un **ciclo** completo:

1. **Percepción** — `capture` toma el recorte fijo `(left, top, width, height)`. `annotate` le superpone una rejilla etiquetada (p. ej. 8×8) que sirve de referencia visual al modelo para estimar posiciones.
2. **Razonamiento** — `reason` envía la imagen anotada + el *system prompt* derivado de la plantilla del juego + un resumen de la memoria de sesión al `VisionLLM`. El modelo devuelve un objeto estructurado `AgentDecision { observation, reasoning, action, confidence, done }`.
3. **Compuerta** — si el modo es `auto`, se pasa directo a ejecutar. Si es `step`, el grafo **se interrumpe** antes de ejecutar; Streamlit muestra la acción propuesta y espera aprobación humana.
4. **Acción** — `execute` convierte la acción (coordenadas normalizadas) a coordenadas absolutas de pantalla y la ejecuta con pyautogui.
5. **Verificación** — `verify` compara el frame anterior con uno nuevo (hash perceptual o diferencia simple) para saber si la pantalla cambió; mantiene un `stuck_count`. Si supera un umbral, dispara `recover`.
6. **Trazabilidad** — en cada ciclo se persiste una `TraceEntry` con la tripleta **qué percibió / qué razonó / qué acción ejecutó**, más metadatos.
7. **Bucle** — vuelve a `capture` salvo que `done` sea cierto o se alcance `max_steps`.

### Contrato de coordenadas (el detalle que lo hace funcionar)

- La región de captura es **fija y conocida**: `(left, top, width, height)`.
- El modelo **nunca** devuelve píxeles absolutos. Devuelve coordenadas **normalizadas `[0,1]`** dentro del fragmento (`x`, `y`, y `x2,y2` para drag).
- La rejilla anotada es solo una **ayuda visual** para que el modelo estime mejor esas fracciones.
- El `ActionExecutor` hace el mapeo determinista: `screen_x = left + x·width`, `screen_y = top + y·height`.

Esto evita pedirle al modelo precisión de píxel (donde un 12B falla) y mantiene el mapeo 100 % determinista y depurable. **No requiere visión por computador clásica**: dibujar una rejilla no es VC.

> Mejora opcional justificada: para juegos con elementos discretos y bien delimitados (tableros, cartas), se puede añadir un *Set-of-Marks* ligero — detectar regiones candidatas con OpenCV (contornos) u OCR, numerarlas y que el modelo elija un número. Lo dejo **fuera del v1** porque la rejilla + coordenadas normalizadas cubre la mayoría de juegos casuales sin introducir dependencia de VC ni puntos de fallo extra. Se activa por configuración si un juego concreto lo necesita.

---

## 4. Integración de LangGraph

LangGraph modela el ciclo como una **máquina de estados** explícita. El estado es un `TypedDict`/Pydantic que viaja por los nodos.

```python
from typing import TypedDict, Annotated
import operator

class AgentState(TypedDict):
    config: GameConfig            # plantilla del juego (inmutable en la sesion)
    frame: bytes                  # ultima captura cruda
    frame_annotated: bytes        # captura con rejilla
    decision: AgentDecision | None
    history: Annotated[list, operator.add]  # memoria de sesion (acciones+observaciones)
    trace: Annotated[list, operator.add]    # entradas de trazabilidad
    step: int
    stuck_count: int
    status: str                   # running | paused | done | error
```

### Grafo de estados y decisiones

```mermaid
flowchart TD
    START([Inicio sesion]) --> CAP[capture]
    CAP --> ANN[annotate]
    ANN --> REASON[reason · VisionLLM]
    REASON -->|done = true| FIN([END])
    REASON -->|continuar| EXEC[execute]
    EXEC --> VERIFY[verify · progreso]
    VERIFY -->|stuck > N| RECOVER[recover · reflexion LLM]
    VERIFY -->|ok| CAP
    RECOVER --> EXEC

    EXEC -. interrupt_before en modo step .-> GATE{{aprobacion humana}}
```

```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

def build_graph(llm, executor, cfg) -> "CompiledGraph":
    g = StateGraph(AgentState)
    g.add_node("capture",  n_capture)
    g.add_node("annotate", n_annotate)
    g.add_node("reason",   make_reason_node(llm))
    g.add_node("execute",  make_execute_node(executor))
    g.add_node("verify",   n_verify)
    g.add_node("recover",  make_recover_node(llm))

    g.add_edge(START, "capture")
    g.add_edge("capture", "annotate")
    g.add_edge("annotate", "reason")

    # tras razonar: terminar o ejecutar
    g.add_conditional_edges(
        "reason",
        lambda s: "END" if s["decision"].done or s["step"] >= cfg.max_steps else "execute",
        {"END": END, "execute": "execute"},
    )
    g.add_edge("execute", "verify")

    # tras verificar: recuperar si atascado, si no seguir el bucle
    g.add_conditional_edges(
        "verify",
        lambda s: "recover" if s["stuck_count"] > cfg.stuck_threshold else "capture",
        {"recover": "recover", "capture": "capture"},
    )
    g.add_edge("recover", "execute")

    # Modo paso a paso = interrupcion ANTES de ejecutar
    interrupt = ["execute"] if cfg.mode == "step" else None
    return g.compile(checkpointer=MemorySaver(), interrupt_before=interrupt)
```

**Cómo LangGraph cubre los requisitos clave:**

- **Modo paso a paso** = `interrupt_before=["execute"]`. El grafo se pausa con la decisión ya tomada; Streamlit la muestra; al aprobar se reanuda con `app.invoke(None, config)`; al rechazar se actualiza el estado para saltar la acción y re-observar.
- **Estado de sesión y pausa/reanudar** = `checkpointer=MemorySaver()` con `thread_id = session_id`. Permite parar e intervenir sin perder contexto.
- **Memoria de sesión** = los reductores `Annotated[list, operator.add]` sobre `history`/`trace` acumulan dentro del *thread*. Al terminar la sesión, el *thread* se descarta (ver §6).

---

## 5. Abstracción del LLM: intercambio limpio Gemma ↔ Gemini

La clave para un intercambio limpio es **normalizar dos cosas**: la construcción del mensaje multimodal (cada SDK codifica la imagen distinto) y la **salida estructurada en un único esquema Pydantic común**. El resto del sistema solo conoce ese esquema.

### Esquema de salida común

```python
from enum import Enum
from pydantic import BaseModel, Field

class ActionType(str, Enum):
    CLICK = "click"; DOUBLE_CLICK = "double_click"; RIGHT_CLICK = "right_click"
    DRAG = "drag"; KEY = "key"; HOTKEY = "hotkey"; WAIT = "wait"; DONE = "done"

class Action(BaseModel):
    type: ActionType
    x: float | None = None          # coords normalizadas [0,1] en el fragmento
    y: float | None = None
    x2: float | None = None         # destino para drag
    y2: float | None = None
    keys: list[str] | None = None   # ["ctrl","z"] o ["enter"]

class AgentDecision(BaseModel):
    observation: str = Field(..., description="Estado del juego visible en pantalla")
    reasoning:   str = Field(..., description="Por que se elige esta accion")
    action:      Action
    confidence:  float = Field(ge=0, le=1)
    done:        bool = False
```

### Interfaz (Protocol) y las dos implementaciones

```python
from typing import Protocol

class VisionLLM(Protocol):
    def decide(self, *, image_png: bytes, system_prompt: str, context: str) -> AgentDecision: ...
```

**On-premise — LM Studio (formato OpenAI API):**

```python
import base64
from openai import OpenAI

class LMStudioVisionLLM:
    def __init__(self, base_url, model, api_key="lm-studio", temperature=0.2):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.temperature = model, temperature

    def decide(self, *, image_png, system_prompt, context) -> AgentDecision:
        b64 = base64.b64encode(image_png).decode()
        resp = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature,
            response_format={"type": "json_schema", "json_schema": {
                "name": "AgentDecision", "schema": AgentDecision.model_json_schema()}},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": context},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]},
            ],
        )
        return AgentDecision.model_validate_json(resp.choices[0].message.content)
```

**Cloud — Gemini (SDK oficial):**

```python
from google import genai
from google.genai import types

class GeminiVisionLLM:
    def __init__(self, model, api_key, temperature=0.2):
        self.client = genai.Client(api_key=api_key)
        self.model, self.temperature = model, temperature

    def decide(self, *, image_png, system_prompt, context) -> AgentDecision:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[context, types.Part.from_bytes(data=image_png, mime_type="image/png")],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt, temperature=self.temperature,
                response_mime_type="application/json", response_schema=AgentDecision,
            ),
        )
        return AgentDecision.model_validate_json(resp.text)
```

**Fábrica (selección por configuración):**

```python
def build_llm(cfg: LLMConfig) -> VisionLLM:
    match cfg.provider:
        case "lmstudio": return LMStudioVisionLLM(cfg.base_url, cfg.model, temperature=cfg.temperature)
        case "gemini":   return GeminiVisionLLM(cfg.model, cfg.api_key, temperature=cfg.temperature)
        case _: raise ValueError(f"Proveedor no soportado: {cfg.provider}")
```

Ambas implementaciones **validan contra el mismo `AgentDecision`**, así que el grafo, el ejecutor y la traza son idénticos para los dos proveedores. Lo único que cambia es el adaptador. Cambiar de Gemma a Gemini es una línea de configuración.

> Nota práctica: un Gemma 12B local cumple peor los esquemas JSON estrictos que Gemini. Mitigaciones: temperatura baja, `json_schema` forzado en LM Studio, y una capa de *retry* con re-prompt si `model_validate_json` falla. Por eso la rejilla + coordenadas normalizadas (§3) son tan importantes: reducen lo que el modelo débil tiene que "adivinar".

### Ejecutor de acciones

```python
import pyautogui
pyautogui.FAILSAFE = True

class ActionExecutor:
    def __init__(self, region):                 # (left, top, width, height)
        self.left, self.top, self.w, self.h = region

    def _xy(self, x, y):                         # normalizado -> pantalla
        return self.left + int(x * self.w), self.top + int(y * self.h)

    def run(self, a: Action):
        match a.type:
            case ActionType.CLICK:        pyautogui.click(*self._xy(a.x, a.y))
            case ActionType.DOUBLE_CLICK: pyautogui.doubleClick(*self._xy(a.x, a.y))
            case ActionType.RIGHT_CLICK:  pyautogui.click(*self._xy(a.x, a.y), button="right")
            case ActionType.DRAG:
                pyautogui.moveTo(*self._xy(a.x, a.y))
                pyautogui.dragTo(*self._xy(a.x2, a.y2), duration=0.4)
            case ActionType.KEY:    pyautogui.press(a.keys[0])
            case ActionType.HOTKEY: pyautogui.hotkey(*a.keys)
            case ActionType.WAIT | ActionType.DONE: pass
```

Cubre los seis tipos de acción exigidos (clic simple/doble/derecho, drag & drop, teclas, shortcuts) más `wait` (re-observar sin actuar) y `done` (fin).

---

## 6. Rol de Streamlit y FastAPI

### Por qué FastAPI sí (justificación)

El bucle del agente es **largo, con estado y monohilo de decisión**. Streamlit **reejecuta su script en cada interacción del usuario**, lo que es incompatible con alojar ahí un bucle que captura, llama al LLM y mueve el ratón durante minutos. Meter el agente en un hilo dentro de Streamlit es frágil y pelea contra su modelo de ejecución.

La solución limpia es **separar responsabilidades**:

- **FastAPI = host del agente y superficie de control.** Mantiene el runtime de LangGraph, el estado de la sesión y el almacén de trazas. Ejecuta el bucle como tarea de fondo. Expone una API REST estable.
- **Streamlit = cliente fino.** Llama a la API, pinta el estado, las decisiones y la traza, y permite intervenir. No contiene lógica del agente.

Esto además habilita el modo paso a paso de forma natural (Streamlit llama a `/approve`) y centraliza la traza para que la UI solo lea.

### Reparto de responsabilidades

| | FastAPI | Streamlit |
|---|---|---|
| Aloja el bucle del agente | ✅ | ❌ |
| Runtime de LangGraph + estado de sesión | ✅ | ❌ |
| Captura / LLM / ejecución de acciones | ✅ | ❌ |
| Almacén de trazas | ✅ (escribe) | lee |
| Cargar configuración entre sesiones | recibe y aplica | edita y envía |
| Visualizar estado/decisiones/traza | ❌ | ✅ |
| Aprobar/rechazar acción (modo step) | endpoint | botones |
| Pausar / reanudar / abortar | endpoints | botones |

### Endpoints de control (esbozo)

```python
@app.post("/session/start")    # carga config, compila grafo, lanza bucle de fondo
@app.post("/session/pause")
@app.post("/session/resume")
@app.post("/session/step")     # avanza un ciclo (modo paso a paso)
@app.post("/session/approve")  # aprueba/rechaza la accion pendiente
@app.post("/session/stop")
@app.get ("/session/state")    # estado actual + ultima decision
@app.get ("/session/trace")    # entradas de traza (paginado)
```

---

## 7. Decisión sobre memoria

### Memoria entre sesiones: **NO**

Razones:

1. **Requisito explícito de independencia** ("cada sesión es completamente independiente"). Persistir estado lo violaría.
2. **El juego cambia entre sesiones.** El estado de partida de una sesión no tiene sentido en otra.
3. **No aporta valor y añade complejidad** (gestión de almacén, invalidación, fugas de contexto entre juegos).

### Memoria dentro de la sesión: **SÍ (imprescindible)**

Sin ella el agente es amnésico turno a turno y cae en patologías típicas:

- **Bucles**: repetir la misma acción inútil sin darse cuenta.
- **Repetir acciones ya fallidas**.
- **Pérdida de progreso**: no recordar qué subobjetivo ya cumplió.

Se implementa con el **estado del grafo + checkpointer de LangGraph** (`thread_id = session_id`). El `history` acumula `(observación, acción, resultado)` recientes y se inyecta resumido en el `context` de cada llamada al LLM. Al terminar la sesión, el *thread* se descarta → vuelta a cero, respetando la independencia.

> Extensión futura descartada a propósito: un "playbook" cacheado por hash de configuración de juego (reusar estrategia al repetir el mismo juego). Lo dejo **fuera** porque contradice la independencia exigida; solo tendría sentido si el requisito se relajara para "repetir muchas veces el mismo juego".

---

## 8. Trazabilidad (nivel medio)

Una `TraceEntry` por ciclo, suficiente para auditar sin *logging* exhaustivo:

```python
class TraceEntry(BaseModel):
    step: int
    ts: float
    thumbnail_path: str       # miniatura del frame anotado
    observation: str          # QUE percibio
    reasoning: str            # QUE razono
    action: Action            # QUE ejecuto
    exec_status: str          # ok | error | skipped
    confidence: float
    provider: str             # lmstudio | gemini
    latency_ms: int
```

- **Almacén**: `JSONL` por sesión (`trace_{session_id}.jsonl`) + miniaturas en disco. Simple, suficiente para "medio", y trivial de leer desde Streamlit. Si se quiere consultar/filtrar mejor, SQLite es el siguiente paso natural sin cambiar el contrato.
- La tripleta **percibió / razonó / ejecutó** sale *gratis* del esquema `AgentDecision`, porque el modelo ya devuelve `observation`, `reasoning` y `action` en una sola llamada.

---

## 9. Plantilla de configuración por juego

```yaml
game:
  name: "2048"
  description: "Puzzle en cuadricula 4x4; fichas con potencias de 2."
  objective: "Combinar fichas hasta alcanzar la ficha 2048."
  mechanics:
    - "Las flechas mueven todas las fichas en una direccion."
    - "Dos fichas iguales adyacentes se fusionan en una del doble."
  rules:
    - "Tras cada movimiento aparece una ficha nueva (2 o 4)."
  win_condition:  "Aparece una ficha 2048."
  lose_condition: "Tablero lleno sin fusiones posibles."

capture:
  region:   { left: 700, top: 300, width: 500, height: 500 }
  grid:     { cols: 8, rows: 8 }        # ayuda visual de grounding
  interval_s: 1.5

llm:
  provider: lmstudio                    # lmstudio | gemini
  model: "gemma-3-12b"
  base_url: "http://localhost:1234/v1"
  temperature: 0.2

run:
  mode: auto                            # auto | step
  max_steps: 300
  stuck_threshold: 4
```

El bloque `game` se inyecta en el *system prompt*; los bloques `capture`/`llm`/`run` configuran captura, ejecutor, fábrica de LLM y grafo. Editable desde Streamlit entre sesiones.

---

## 10. Estructura de proyecto sugerida

```
agente-juegos/
├─ api/                  # FastAPI: host del agente + control + traza
│  ├─ main.py            # endpoints /session/*
│  └─ session.py         # ciclo de vida de la sesion, tarea de fondo
├─ agent/
│  ├─ graph.py           # build_graph(): nodos + aristas LangGraph
│  ├─ nodes.py           # capture/annotate/reason/execute/verify/recover
│  ├─ state.py           # AgentState, GameConfig
│  └─ prompts.py         # system prompt desde plantilla, context desde history
├─ llm/
│  ├─ base.py            # Protocol VisionLLM + AgentDecision + Action
│  ├─ lmstudio.py        # adaptador OpenAI-compatible
│  ├─ gemini.py          # adaptador Gemini
│  └─ factory.py         # build_llm()
├─ osio/                 # (era io/; renombrado, ver nota)
│  ├─ capture.py         # captura region fija (mss)
│  ├─ annotate.py        # rejilla etiquetada (Pillow)
│  └─ executor.py        # ActionExecutor (pyautogui)
├─ tracing/              # (era trace/; renombrado, ver nota)
│  └─ store.py           # JSONL + miniaturas
├─ ui/
│  └─ streamlit_app.py   # cliente de control y monitorizacion
├─ tests/                # suite de pytest
└─ configs/
   └─ 2048.yaml
```

> **Nota de implementación (Fase 0).** Tres paquetes se renombraron respecto al
> árbol original para no sombrear módulos de la stdlib que se importan en tiempo de
> ejecución: `io/`→`osio/` (la stdlib `io` la usan Pillow, mss, openai…),
> `trace/`→`tracing/` (stdlib `trace`) y `test/`→`tests/` (paquete interno `test`
> de CPython, además de la convención de pytest). El nombre top-level del paquete es
> lo único que cambia; las responsabilidades y contratos son los descritos arriba.

---

## 11. Resumen del recorrido de un ciclo

1. `capture` → recorte fijo de pantalla (mss).
2. `annotate` → rejilla 8×8 superpuesta (Pillow).
3. `reason` → `VisionLLM.decide(...)` → `AgentDecision`; se anexa a `history` y se escribe `TraceEntry`.
4. *Decisión*: `done`/`max_steps` → END; modo `step` → interrupción y espera de aprobación; modo `auto` → seguir.
5. `execute` → coordenadas normalizadas → pantalla → pyautogui.
6. `verify` → ¿cambió la pantalla? actualiza `stuck_count`; si atasco → `recover` (reflexión LLM) → reintento.
7. Vuelta a `capture`.

Streamlit observa todo esto leyendo `/session/state` y `/session/trace`, y puede pausar, reanudar, aprobar acciones o cambiar de juego entre sesiones.
